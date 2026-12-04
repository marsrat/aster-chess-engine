"""Local board for the Aster engines.

Run from anywhere:

    py gui/server.py

The page is served at http://127.0.0.1:8765 and speaks UCI to the engines
listed in work/elo_roundrobin.py, plus the stronger opponents and the
Altair, Pingu, and Topple anchors.
"""

from __future__ import annotations

import ast
import json
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
STATIC = Path(__file__).resolve().parent / "static"
sys.path.insert(0, str(WORK / "toolchain"))
import chess
import chess.pgn

HOST = "127.0.0.1"
START_FEN = chess.STARTING_FEN
LATEST = {
    "Aster 1.4 checks",
    "Aster 1.4 eval fit",
    "Aster 1.4 combined",
    "Aster 1.4 combined build",
    "Aster 1.4 clock v21",
    "Aster 1.4 threat",
    "Aster 1.4 captures",
}
STRONG = [
    ("Stockfish 19", WORK / "opponents" / "stockfish" / "stockfish.exe"),
    ("Berserk 14", WORK / "opponents" / "berserk" / "berserk.exe"),
    ("RubiChess 20240817", WORK / "opponents" / "rubichess" / "RubiChess.exe"),
]
ANCHORS = [
    ("Altair 3.0.0", WORK / "v18-anchors" / "Altair-3.0.0.exe"),
    ("Pingu 4.0.0", WORK / "v18-anchors" / "Pingu-4.0.0.exe"),
    ("Topple 0.8.0", WORK / "v18-anchors" / "Topple-0.8.0.exe"),
]
CREATE_FLAGS = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

GAMES = {}
GAMES_LOCK = threading.Lock()
CURRENT = None


class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def slugify(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def load_engine_table():
    text = (WORK / "elo_roundrobin.py").read_text(encoding="utf-8")
    module = ast.parse(text)
    for node in module.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "ENGINES":
                    return ast.literal_eval(node.value)
    raise RuntimeError("could not read the engine table")


def catalog():
    rows = []
    seen = set()
    for name, rel, _aliases in load_engine_table():
        path = (WORK / rel).resolve()
        if not path.exists():
            continue
        if name in LATEST:
            group = "latest"
        elif name.startswith("Aster 1.4"):
            group = "1.4"
        else:
            group = "earlier"
        ident = slugify(name)
        if ident in seen:
            continue
        seen.add(ident)
        rows.append({"id": ident, "name": name, "group": group, "path": str(path)})
    order = {"latest": 0, "1.4": 1, "earlier": 2}
    grouped = {key: [] for key in order}
    for row in rows:
        grouped[row["group"]].append(row)
    ordered = []
    for key in order:
        ordered.extend(reversed(grouped[key]))
    for name, path in STRONG:
        if path.exists():
            ordered.append({"id": slugify(name), "name": name, "group": "strong", "path": str(path)})
    for name, path in ANCHORS:
        if path.exists():
            ordered.append({"id": slugify(name), "name": name, "group": "reference", "path": str(path)})
    return ordered


def engine_by_id(ident):
    if not ident:
        return None
    for row in catalog():
        if row["id"] == ident:
            return row
    raise ApiError(400, "unknown engine")


def side_name(side):
    return "white" if side == chess.WHITE else "black"


def parse_info(line):
    if not line.startswith("info ") or " score " not in line:
        return None
    if "lowerbound" in line or "upperbound" in line:
        return None
    parts = line.split()
    data = {"multipv": 1, "pv": []}
    index = 1
    while index < len(parts):
        key = parts[index]
        if key == "pv":
            data["pv"] = parts[index + 1:]
            break
        if key in ("depth", "seldepth", "multipv", "nodes", "nps", "time", "hashfull") and index + 1 < len(parts):
            try:
                data[key] = int(parts[index + 1])
            except ValueError:
                return None
            index += 2
            continue
        if key == "score" and index + 2 < len(parts):
            data["kind"] = parts[index + 1]
            try:
                data["score"] = int(parts[index + 2])
            except ValueError:
                return None
            index += 3
            continue
        index += 1
    if "kind" not in data or "depth" not in data:
        return None
    return data


def format_pv(snapshot, ucis):
    board = snapshot.copy()
    parts = []
    for text in ucis[:16]:
        try:
            move = chess.Move.from_uci(text)
        except ValueError:
            break
        if move not in board.legal_moves:
            break
        san = board.san(move)
        if board.turn == chess.WHITE:
            parts.append(f"{board.fullmove_number}. {san}")
        elif not parts:
            parts.append(f"{board.fullmove_number}... {san}")
        else:
            parts.append(san)
        board.push(move)
    return " ".join(parts)


def white_score(kind, score, turn):
    sign = 1 if turn == chess.WHITE else -1
    if kind == "mate":
        return {"mate": score * sign, "cp": None}
    return {"mate": None, "cp": score * sign}


class UciEngine:
    def __init__(self, spec, threads, hash_mb, multipv):
        self.spec = spec
        self.threads = threads
        self.hash_mb = hash_mb
        self.multipv = multipv
        self.proc = None
        self.lines = queue.Queue()
        self.err = []
        self.io_lock = threading.Lock()
        self.searching = False
        self.current_attempt = None
        self.void_attempt = None
        self.options = set()
        self.uci_name = spec["name"]

    def open(self):
        self.proc = subprocess.Popen(
            [self.spec["path"]],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            cwd=str(Path(self.spec["path"]).parent),
            creationflags=CREATE_FLAGS,
        )
        threading.Thread(target=self._read_out, daemon=True).start()
        threading.Thread(target=self._read_err, daemon=True).start()
        self._write("uci")
        banner = self._wait("uciok", 12)
        self.uci_name = next((line[8:] for line in banner if line.startswith("id name ")), self.spec["name"])
        self.options = set()
        for line in banner:
            if line.startswith("option name ") and " type " in line:
                self.options.add(line[12:line.index(" type ")])
        for key, value in (
            ("Threads", self.threads),
            ("Hash", self.hash_mb),
            ("MultiPV", self.multipv),
            ("Ponder", "false"),
            ("Move Overhead", 30),
        ):
            if key in self.options:
                self._write(f"setoption name {key} value {value}")
        self._write("ucinewgame")
        self._write("isready")
        self._wait("readyok", 12)

    def _read_out(self):
        try:
            for line in self.proc.stdout:
                self.lines.put(line.rstrip("\r\n"))
        finally:
            self.lines.put(None)

    def _read_err(self):
        try:
            for line in self.proc.stderr:
                self.err.append(line.rstrip())
                del self.err[:-12]
        except Exception:
            pass

    def _write(self, command):
        if self.proc is None or self.proc.poll() is not None:
            raise ApiError(500, f"{self.spec['name']} is not running")
        self.proc.stdin.write(command + "\n")
        self.proc.stdin.flush()

    def _wait(self, prefix, timeout):
        found = []
        deadline = time.monotonic() + timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                tail = self.err[-3:]
                raise ApiError(500, f"{self.spec['name']} timed out waiting for {prefix}" + (f" ({tail})" if tail else ""))
            try:
                line = self.lines.get(timeout=left)
            except queue.Empty as exc:
                raise ApiError(500, f"{self.spec['name']} timed out waiting for {prefix}") from exc
            if line is None:
                tail = "; ".join(self.err[-3:])
                raise ApiError(500, f"{self.spec['name']} exited before {prefix}" + (f" ({tail})" if tail else ""))
            found.append(line)
            if line.startswith(prefix):
                return found

    def void(self, attempt):
        with self.io_lock:
            if self.searching and self.current_attempt == attempt:
                try:
                    self._write("stop")
                except ApiError:
                    pass
            else:
                self.void_attempt = attempt

    def search(self, attempt, position, go, on_info):
        with self.io_lock:
            if self.void_attempt == attempt:
                self.void_attempt = None
                return None
            self.current_attempt = attempt
            self.searching = True
            try:
                self._write(position)
                self._write(go)
            except Exception:
                self.searching = False
                self.current_attempt = None
                raise
        try:
            while True:
                line = self.lines.get()
                if line is None:
                    tail = "; ".join(self.err[-3:])
                    raise ApiError(500, f"{self.spec['name']} exited during search" + (f" ({tail})" if tail else ""))
                if line.startswith("bestmove"):
                    parts = line.split()
                    return parts[1] if len(parts) > 1 else "0000"
                info = parse_info(line)
                if info and on_info:
                    on_info(info)
        finally:
            with self.io_lock:
                self.searching = False
                self.current_attempt = None

    def close(self):
        proc = self.proc
        if proc is None:
            return
        try:
            if proc.poll() is None:
                with self.io_lock:
                    try:
                        if self.searching:
                            self._write("stop")
                        self._write("quit")
                    except Exception:
                        pass
                try:
                    proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


class Game:
    def __init__(self, settings):
        self.id = uuid.uuid4().hex[:12]
        self.mode = settings["mode"]
        self.threads = settings["threads"]
        self.hash_mb = settings["hashMb"]
        self.multipv = settings["multipv"]
        self.movetime = settings["movetime"]
        self.base_ms = settings["baseMs"]
        self.increment = settings["incMs"]
        self.unlimited = self.mode == "analysis" or self.base_ms <= 0
        self.human = settings["human"]
        self.root_fen = settings["fen"] or START_FEN
        self.board = chess.Board(self.root_fen)
        if not self.board.is_valid():
            raise ApiError(400, "invalid position")
        self.records = []
        self.clocks = {chess.WHITE: float(max(self.base_ms, 0)), chess.BLACK: float(max(self.base_ms, 0))}
        self.turn_started = time.monotonic()
        self.paused = False
        self.paused_at = None
        self.status = "playing"
        self.reason = None
        self.result = None
        self.error = None
        self.phase = "boot"
        self.boot_message = "Starting engine"
        self.specs = settings["specs"]
        self.engines = {chess.WHITE: None, chess.BLACK: None}
        self.analysis = None
        self.names = settings["names"]
        self.lock = threading.RLock()
        self.cv = threading.Condition(self.lock)
        self.subs = []
        self.last_state = None
        self.alive = True
        self.closed = False
        self.thinking = False
        self.inflight = None
        self.active = None
        self.token = 1
        self.booting = True
        self.info_at = {}
        self.latest_infos = {}
        self.evals = {}
        self.worker = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._publish()
        self.worker.start()

    def subscribe(self):
        inbox = queue.Queue()
        with self.lock:
            self.subs.append(inbox)
            if self.last_state:
                inbox.put(self.last_state)
        return inbox

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.alive = False
            self.token += 1
            active = self.active
            attempt = self.inflight
            self.cv.notify_all()
        if active and attempt is not None:
            active.void(attempt)
        self.worker.join(timeout=2)
        for engine in self._all_engines():
            engine.close()
        with self.lock:
            self._fanout({"type": "bye"})
            for inbox in list(self.subs):
                inbox.put(None)
            self.subs.clear()

    def snapshot(self):
        with self.lock:
            return self.last_state

    def move(self, uci, ply):
        with self.lock:
            if self.booting:
                raise ApiError(409, "the engine is still starting")
            if not self.alive:
                raise ApiError(409, "the game is closed")
            if self.mode == "watch":
                raise ApiError(409, "this match is playing itself")
            ply = int(ply)
            if ply < 0 or ply > len(self.records):
                raise ApiError(400, "that position is gone")
            if self.mode == "play":
                if self.thinking:
                    raise ApiError(409, "wait for the engine")
                if ply != len(self.records):
                    raise ApiError(409, "take back before playing a different move")
                if self.status != "playing":
                    raise ApiError(409, "the game is over")
                if self.board.turn != self.human:
                    raise ApiError(409, "not your turn")
            active = None
            attempt = None
            if ply < len(self.records):
                self._truncate(ply)
            try:
                move = chess.Move.from_uci(uci)
            except ValueError as exc:
                raise ApiError(400, "could not read that move") from exc
            if move not in self.board.legal_moves:
                raise ApiError(400, "illegal move")
            side = self.board.turn
            if self.mode == "play" and not self.unlimited:
                if self._remaining(side) <= 0:
                    self._finish_time(side)
                    self._publish()
                    return
                self._charge(side)
            san = self.board.san(move)
            self.board.push(move)
            self.records.append({
                "uci": move.uci(),
                "san": san,
                "white": self.clocks[chess.WHITE],
                "black": self.clocks[chess.BLACK],
            })
            self.turn_started = time.monotonic()
            self._finish_if_over()
            if self.mode == "analysis":
                self.token += 1
                if self.thinking and self.active:
                    active = self.active
                    attempt = self.inflight
            self._publish()
            self.cv.notify_all()
        if active and attempt is not None:
            active.void(attempt)

    def takeback(self):
        with self.lock:
            if self.booting or not self.alive:
                raise ApiError(409, "not ready")
            target = self._takeback_target()
            if target == len(self.records):
                return
            if self.thinking and self.active:
                self.token += 1
                self._pending = ("truncate", target)
                active = self.active
                attempt = self.inflight
            else:
                self._truncate(target)
                self._publish()
                self.cv.notify_all()
                return
        active.void(attempt)

    def resign(self):
        with self.lock:
            if self.mode != "play" or self.human is None:
                raise ApiError(409, "nobody to resign")
            if self.status != "playing" or self.booting:
                raise ApiError(409, "the game is not in progress")
            self.status = "finished"
            self.reason = "resignation"
            self.result = "0-1" if self.human == chess.WHITE else "1-0"
            active, attempt = self._interrupt_locked()
            self._publish()
        if active:
            active.void(attempt)

    def flag(self, color):
        with self.lock:
            if self.unlimited or self.status != "playing" or self.booting:
                return {"flagged": False}
            side = chess.WHITE if color == "white" else chess.BLACK
            if self.board.turn != side:
                return {"flagged": False}
            if self._remaining(side) > 180:
                return {"flagged": False, "left": self._remaining(side)}
            self._finish_time(side)
            active, attempt = self._interrupt_locked()
            self._publish()
        if active:
            active.void(attempt)
        return {"flagged": True}

    def legal(self, ply):
        with self.lock:
            ply = int(ply)
            if ply < 0 or ply > len(self.records):
                raise ApiError(400, "that position is gone")
            board = self._board_at(ply)
            return [move.uci() for move in board.legal_moves]

    def pgn_text(self):
        with self.lock:
            game = chess.pgn.Game.from_board(self.board)
            game.headers["Event"] = "Aster"
            game.headers["Site"] = "local"
            game.headers["White"] = self.names[chess.WHITE]
            game.headers["Black"] = self.names[chess.BLACK]
            game.headers["Result"] = self.result or "*"
            if self.reason:
                game.headers["Termination"] = self.reason
            return str(game)

    def _interrupt_locked(self):
        self.token += 1
        if self.thinking and self.active:
            return self.active, self.inflight
        return None, None

    def _run(self):
        try:
            self._boot()
            while True:
                with self.lock:
                    if not self.alive:
                        return
                    job = self._next_job()
                    if job is None:
                        self.cv.wait(timeout=0.25)
                        continue
                self._run_job(job)
        except Exception as exc:
            self._fail(str(exc))

    def _boot(self):
        labels = [spec["name"] for spec in self.specs.values() if spec]
        with self.lock:
            self.boot_message = "Starting " + " and ".join(labels)
            self._publish()
        try:
            if self.mode == "analysis":
                spec = self.specs["analysis"]
                engine = UciEngine(spec, self.threads, self.hash_mb, self.multipv)
                engine.open()
                self.analysis = engine
            else:
                for side in (chess.WHITE, chess.BLACK):
                    spec = self.specs[side]
                    if not spec:
                        continue
                    engine = UciEngine(spec, self.threads, self.hash_mb, 1)
                    engine.open()
                    self.engines[side] = engine
        except Exception as exc:
            self._fail(str(exc))
            return
        with self.lock:
            if not self.alive:
                return
            self.booting = False
            self.phase = "ready"
            self.turn_started = time.monotonic()
            self._finish_if_over()
            self._publish()
            self.cv.notify_all()

    def _next_job(self):
        if self.booting or not self.alive or self.paused:
            return None
        if self.mode == "analysis":
            if self.status == "finished" or self.board.is_game_over():
                return None
            if getattr(self, "_analysis_ready", False) is False:
                self._analysis_ready = True
            token = self.token
            self.thinking = True
            self.inflight = token
            self.active = self.analysis
            self.latest_infos = {}
            return {
                "kind": "analysis",
                "token": token,
                "engine": self.analysis,
                "position": self._position_cmd(),
                "go": "go infinite",
                "board": self.board.copy(),
                "ply": len(self.records),
                "side": self.board.turn,
            }
        if self.status != "playing":
            return None
        side = self.board.turn
        engine = self.engines[side]
        if engine is None:
            return None
        token = self.token
        self.thinking = True
        self.inflight = token
        self.active = engine
        self.turn_started = time.monotonic()
        self.latest_infos = {}
        return {
            "kind": "move",
            "token": token,
            "side": side,
            "engine": engine,
            "position": self._position_cmd(),
            "go": self._go_cmd(),
            "board": self.board.copy(),
            "clock": self.clocks[side],
            "ply": len(self.records),
        }

    def _run_job(self, job):
        token = job["token"]
        stamps = {}

        def on_info(info):
            now = time.monotonic()
            key = info.get("multipv", 1)
            previous = stamps.get(key)
            if previous and previous[0] == info["depth"] and now - previous[1] < 0.12:
                return
            stamps[key] = (info["depth"], now)
            scored = white_score(info["kind"], info["score"], job["board"].turn)
            event = {
                "type": "info",
                "multipv": key,
                "depth": info["depth"],
                "seldepth": info.get("seldepth"),
                "nodes": info.get("nodes"),
                "nps": info.get("nps"),
                "time": info.get("time"),
                "pv": format_pv(job["board"], info.get("pv") or []),
                "cp": scored["cp"],
                "mate": scored["mate"],
            }
            with self.lock:
                if token != self.token or not self.alive:
                    return
                self.latest_infos[key] = event
            self._fanout(event)

        started = time.monotonic()
        try:
            best = job["engine"].search(token, job["position"], job["go"], on_info)
        except Exception as exc:
            self._fail(str(exc))
            return
        elapsed = (time.monotonic() - started) * 1000
        with self.lock:
            pending = getattr(self, "_pending", None)
            self._pending = None
            self.thinking = False
            self.active = None
            self.inflight = None
            self._remember_eval(job)
            if not self.alive:
                return
            if pending and pending[0] == "truncate":
                self._truncate(pending[1])
                self._publish()
                self.cv.notify_all()
                return
            if token != self.token or self.status != "playing" or job["kind"] != "move" or best is None:
                self._publish()
                self.cv.notify_all()
                return
            self._apply_engine_move(job["side"], best, elapsed, job["clock"])
            self._publish()
            self.cv.notify_all()

    def _remember_eval(self, job):
        ply = job.get("ply")
        if ply is None or ply > len(self.records) or not self.latest_infos:
            return
        side = job.get("side")
        self.evals[ply] = {
            "side": side_name(side) if side is not None else None,
            "lines": [self.latest_infos[key] for key in sorted(self.latest_infos)],
        }

    def _public_evals(self):
        published = []
        for ply in range(len(self.records) + 1):
            pack = self.evals.get(ply)
            if not pack:
                published.append(None)
                continue
            published.append({
                "side": pack["side"],
                "lines": [
                    {
                        "multipv": line["multipv"],
                        "depth": line["depth"],
                        "cp": line["cp"],
                        "mate": line["mate"],
                        "pv": line["pv"],
                        "nps": line.get("nps"),
                    }
                    for line in pack["lines"]
                ],
            })
        return published

    def _apply_engine_move(self, side, text, elapsed, clock_at_start):
        if text in ("0000", "(none)", "none"):
            self._finish_if_over()
            return
        try:
            move = chess.Move.from_uci(text)
        except ValueError:
            self._fail(f"{self.names[side]} returned {text}")
            return
        if move not in self.board.legal_moves:
            self._fail(f"{self.names[side]} played an illegal move ({text})")
            return
        mate = False
        if not self.unlimited and elapsed > clock_at_start + 120:
            trial = self.board.copy()
            trial.push(move)
            mate = trial.is_checkmate()
            if not mate:
                self._finish_time(side)
                return
        if not self.unlimited:
            spent = 0 if mate and elapsed > clock_at_start else elapsed
            self.clocks[side] = max(0, clock_at_start - spent) + self.increment
        san = self.board.san(move)
        self.board.push(move)
        self.records.append({
            "uci": move.uci(),
            "san": san,
            "white": self.clocks[chess.WHITE],
            "black": self.clocks[chess.BLACK],
        })
        self.turn_started = time.monotonic()
        self._finish_if_over()

    def _fail(self, message):
        with self.lock:
            if self.phase == "error":
                return
            self.alive = False
            self.booting = False
            self.phase = "error"
            self.status = "finished"
            self.reason = "error"
            self.error = message
            self.thinking = False
            self._publish()
            self.cv.notify_all()

    def _all_engines(self):
        found = []
        for engine in self.engines.values():
            if engine:
                found.append(engine)
        if self.analysis:
            found.append(self.analysis)
        return found

    def _position_cmd(self):
        command = "position startpos" if self.root_fen == START_FEN else "position fen " + self.root_fen
        if self.records:
            command += " moves " + " ".join(record["uci"] for record in self.records)
        return command

    def _go_cmd(self):
        if self.unlimited:
            return f"go movetime {int(self.movetime)}"
        white = max(1, int(self._remaining(chess.WHITE)))
        black = max(1, int(self._remaining(chess.BLACK)))
        inc = int(self.increment)
        return f"go wtime {white} btime {black} winc {inc} binc {inc}"

    def _remaining(self, side):
        base = self.clocks[side]
        if self.unlimited or self.status != "playing" or self.board.turn != side:
            return base
        if self.paused and self.paused_at is not None:
            elapsed = self.paused_at - self.turn_started
        else:
            elapsed = time.monotonic() - self.turn_started
        return base - elapsed * 1000

    def _charge(self, side):
        left = self._remaining(side)
        self.clocks[side] = max(0, left) + self.increment

    def _finish_if_over(self):
        if self.status != "playing":
            return True
        outcome = self.board.outcome(claim_draw=self.mode != "analysis")
        if outcome is None:
            return False
        self.status = "finished"
        self.result = outcome.result()
        self.reason = outcome.termination.name.lower()
        return True

    def _finish_time(self, side):
        self.clocks[side] = 0
        self.status = "finished"
        self.reason = "time"
        opponent = not side
        if self.board.has_insufficient_material(opponent):
            self.result = "1/2-1/2"
        else:
            self.result = "0-1" if side == chess.WHITE else "1-0"

    def _truncate(self, ply):
        self.latest_infos = {}
        self.evals = {key: pack for key, pack in self.evals.items() if key < ply}
        del self.records[ply:]
        self.board = self._board_at(ply)
        if ply == 0:
            self.clocks = {chess.WHITE: float(max(self.base_ms, 0)), chess.BLACK: float(max(self.base_ms, 0))}
        else:
            last = self.records[ply - 1]
            self.clocks = {chess.WHITE: last["white"], chess.BLACK: last["black"]}
        self.status = "playing"
        self.result = None
        self.reason = None
        self.error = None
        self.phase = "ready"
        self.turn_started = time.monotonic()
        self._finish_if_over()

    def _takeback_target(self):
        ply = len(self.records)
        if ply == 0:
            return 0
        if self.mode != "play" or self.human is None:
            return ply - 1
        if self._side_at(ply) == self.human:
            return max(0, ply - 2)
        return ply - 1

    def _side_at(self, ply):
        return self.board.turn if (len(self.records) - ply) % 2 == 0 else not self.board.turn

    def _board_at(self, ply):
        board = chess.Board(self.root_fen)
        for record in self.records[:ply]:
            board.push_uci(record["uci"])
        return board

    def _verdict(self):
        if self.phase == "error":
            return {"title": "Engine error", "detail": self.error or "the engine stopped"}
        if self.status != "finished":
            return None
        detail = {
            "checkmate": "by checkmate",
            "stalemate": "by stalemate",
            "insufficient_material": "by insufficient material",
            "fifty_moves": "by the fifty-move rule",
            "seventyfive_moves": "by the seventy-five-move rule",
            "threefold_repetition": "by repetition",
            "fivefold_repetition": "by repetition",
            "resignation": "by resignation",
            "time": "on time",
        }.get(self.reason, self.reason or "")
        if self.result == "1/2-1/2":
            title = "Draw"
        elif self.mode == "play" and self.human is not None:
            human_won = (self.result == "1-0") == (self.human == chess.WHITE)
            title = "You won" if human_won else "You lost"
        else:
            title = "White won" if self.result == "1-0" else "Black won"
        return {"title": title, "detail": detail}

    def _state_event(self):
        board = self._root_board_live()
        moves = []
        for record in self.records:
            board.push_uci(record["uci"])
            moves.append({
                "uci": record["uci"],
                "san": record["san"],
                "fen": board.fen(),
                "check": board.is_check(),
                "white": int(record["white"]),
                "black": int(record["black"]),
            })
        running = None
        if not self.unlimited and self.status == "playing" and not self.paused and not self.booting:
            running = side_name(self.board.turn)
        thinking = None
        if self.thinking:
            if self.mode == "analysis":
                thinking = side_name(self.board.turn)
            elif self.board.turn in self.engines and self.engines[self.board.turn]:
                thinking = side_name(self.board.turn)
        players = {}
        for side in (chess.WHITE, chess.BLACK):
            if self.mode == "analysis" or self.specs.get(side) is None:
                kind = "human"
            else:
                kind = "engine"
            players[side_name(side)] = {"name": self.names[side], "kind": kind}
        if self.mode == "analysis":
            players["white"]["kind"] = "human"
            players["black"]["kind"] = "human"
            players["engine"] = self.names.get("analysis")
        return {
            "type": "state",
            "id": self.id,
            "phase": self.phase,
            "message": self.boot_message if self.phase == "boot" else self.error,
            "mode": self.mode,
            "fen": self.board.fen() if self.phase != "boot" else self.root_fen,
            "startFen": self.root_fen,
            "check": self.board.is_check(),
            "moves": moves,
            "legal": [] if self.booting or self.status != "playing" else [move.uci() for move in self.board.legal_moves],
            "turn": side_name(self.board.turn),
            "status": self.status,
            "result": self.result,
            "reason": self.reason,
            "verdict": self._verdict(),
            "players": players,
            "thinking": thinking,
            "startCheck": chess.Board(self.root_fen).is_check(),
            "clocks": {
                "white": int(max(0, self._remaining(chess.WHITE))),
                "black": int(max(0, self._remaining(chess.BLACK))),
                "base": int(max(self.base_ms, 0)),
                "increment": int(self.increment),
                "running": running,
                "unlimited": self.unlimited,
            },
            "human": side_name(self.human) if self.human is not None else None,
            "canMove": self._can_human_move(),
            "pgn": self._pgn_unlocked(),
            "infos": list(self.latest_infos.values()),
            "evals": self._public_evals(),
        }

    def _root_board_live(self):
        return chess.Board(self.root_fen)

    def _can_human_move(self):
        if self.booting or self.status != "playing":
            return self.mode == "analysis" and not self.booting and not self.board.is_game_over()
        if self.mode == "analysis":
            return not self.board.is_game_over()
        if self.mode == "watch":
            return False
        return (not self.thinking) and self.board.turn == self.human

    def _pgn_unlocked(self):
        if self.phase == "boot":
            return ""
        try:
            game = chess.pgn.Game.from_board(self.board)
        except Exception:
            return ""
        game.headers["Event"] = "Aster"
        game.headers["Site"] = "local"
        game.headers["White"] = self.names[chess.WHITE]
        game.headers["Black"] = self.names[chess.BLACK]
        game.headers["Result"] = self.result or "*"
        return str(game)

    def _publish(self):
        event = self._state_event()
        self.last_state = event
        self._fanout(event)

    def _fanout(self, event):
        with self.lock:
            targets = list(self.subs)
        for inbox in targets:
            try:
                inbox.put_nowait(event)
            except Exception:
                pass


def parse_settings(data):
    mode = data.get("mode")
    if mode not in ("play", "watch", "analysis"):
        raise ApiError(400, "unknown mode")
    threads = max(1, min(16, int(data.get("threads") or 1)))
    hash_mb = max(1, min(512, int(data.get("hashMb") or 64)))
    multipv = max(1, min(8, int(data.get("multipv") or 1)))
    movetime = max(50, min(60000, int(data.get("movetime") or 1000)))
    base_ms = max(0, int(data.get("baseMs") or 0))
    inc_ms = max(0, int(data.get("incMs") or 0))
    fen = None
    if data.get("fen"):
        try:
            board = chess.Board(str(data["fen"]).strip())
        except ValueError as exc:
            raise ApiError(400, "could not read that FEN") from exc
        if not board.is_valid():
            raise ApiError(400, "invalid position")
        fen = board.fen()
    human = data.get("human")
    if human == "random":
        human = "white" if uuid.uuid4().int & 1 else "black"
    if human not in ("white", "black", None):
        raise ApiError(400, "choose a color")
    specs = {chess.WHITE: None, chess.BLACK: None, "analysis": None}
    names = {chess.WHITE: "Luke", chess.BLACK: "Luke", "analysis": None}
    if mode == "analysis":
        spec = engine_by_id(data.get("engineId"))
        if spec is None:
            raise ApiError(400, "choose an engine")
        specs["analysis"] = spec
        names[chess.WHITE] = "White"
        names[chess.BLACK] = "Black"
        names["analysis"] = spec["name"]
        human = None
    elif mode == "watch":
        white = engine_by_id(data.get("whiteId"))
        black = engine_by_id(data.get("blackId"))
        if white is None or black is None:
            raise ApiError(400, "choose both engines")
        specs[chess.WHITE] = white
        specs[chess.BLACK] = black
        names[chess.WHITE] = white["name"]
        names[chess.BLACK] = black["name"] + (" · Black" if white["name"] == black["name"] else "")
        if white["name"] == black["name"]:
            names[chess.WHITE] += " · White"
        human = None
    else:
        if human not in ("white", "black"):
            human = "white"
        engine_side = chess.BLACK if human == "white" else chess.WHITE
        spec = engine_by_id(data.get("engineId"))
        if spec is None:
            raise ApiError(400, "choose an engine")
        specs[engine_side] = spec
        names[engine_side] = spec["name"]
        names[chess.WHITE if human == "white" else chess.BLACK] = "Luke"
        human = chess.WHITE if human == "white" else chess.BLACK
    return {
        "mode": mode,
        "threads": threads,
        "hashMb": hash_mb,
        "multipv": multipv if mode == "analysis" else 1,
        "movetime": movetime,
        "baseMs": base_ms,
        "incMs": inc_ms,
        "fen": fen if mode == "analysis" else None,
        "human": human,
        "specs": specs,
        "names": names,
    }


def create_game(data):
    global CURRENT
    settings = parse_settings(data)
    game = Game(settings)
    with GAMES_LOCK:
        old = CURRENT
        GAMES[game.id] = game
        CURRENT = game
    if old is not None:
        old.close()
        with GAMES_LOCK:
            GAMES.pop(old.id, None)
    game.start()
    return game


def get_game(ident):
    with GAMES_LOCK:
        game = GAMES.get(ident)
    if game is None:
        raise ApiError(404, "no game")
    return game


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        message = fmt % args
        if "/events" in message or re.search(r"GET /api/games/[0-9a-f]+ HTTP", message):
            return
        sys.stderr.write("%s %s\n" % (self.address_string(), message))

    def do_GET(self):
        parsed = urlparse(self.path)
        try:
            if parsed.path in ("/", "/index.html"):
                self._file(STATIC / "index.html")
                return
            if parsed.path.startswith("/static/"):
                target = (STATIC / parsed.path[len("/static/"):]).resolve()
                if STATIC.resolve() not in target.parents and target != STATIC.resolve():
                    self._json(403, {"error": "forbidden"})
                    return
                self._file(target)
                return
            if parsed.path == "/api/engines":
                rows = [{"id": row["id"], "name": row["name"], "group": row["group"]} for row in catalog()]
                self._json(200, {"engines": rows})
                return
            match = re.fullmatch(r"/api/games/([a-f0-9]+)", parsed.path)
            if match:
                self._json(200, get_game(match.group(1)).snapshot() or {"type": "state", "phase": "boot"})
                return
            match = re.fullmatch(r"/api/games/([a-f0-9]+)/events", parsed.path)
            if match:
                self._events(get_game(match.group(1)))
                return
            match = re.fullmatch(r"/api/games/([a-f0-9]+)/legal", parsed.path)
            if match:
                query = parse_qs(parsed.query)
                ply = int(query.get("ply", ["0"])[0])
                self._json(200, {"legal": get_game(match.group(1)).legal(ply)})
                return
            match = re.fullmatch(r"/api/games/([a-f0-9]+)/pgn", parsed.path)
            if match:
                text = get_game(match.group(1)).pgn_text().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(text)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(text)
                return
            self._json(404, {"error": "not found"})
        except ApiError as exc:
            self._json(exc.status, {"error": str(exc)})
        except Exception as exc:
            self._json(500, {"error": str(exc)})

    def do_POST(self):
        parsed = urlparse(self.path)
        try:
            data = self._body()
            if parsed.path == "/api/games":
                game = create_game(data)
                self._json(200, {"id": game.id})
                return
            match = re.fullmatch(r"/api/games/([a-f0-9]+)/move", parsed.path)
            if match:
                game = get_game(match.group(1))
                game.move(str(data.get("uci") or ""), data.get("ply", 0))
                self._json(200, game.snapshot() or {"ok": True})
                return
            match = re.fullmatch(r"/api/games/([a-f0-9]+)/takeback", parsed.path)
            if match:
                game = get_game(match.group(1))
                game.takeback()
                self._json(200, game.snapshot() or {"ok": True})
                return
            match = re.fullmatch(r"/api/games/([a-f0-9]+)/resign", parsed.path)
            if match:
                game = get_game(match.group(1))
                game.resign()
                self._json(200, game.snapshot() or {"ok": True})
                return
            match = re.fullmatch(r"/api/games/([a-f0-9]+)/flag", parsed.path)
            if match:
                self._json(200, get_game(match.group(1)).flag(str(data.get("color") or "")))
                return
            match = re.fullmatch(r"/api/games/([a-f0-9]+)/close", parsed.path)
            if match:
                game = get_game(match.group(1))
                game.close()
                with GAMES_LOCK:
                    GAMES.pop(game.id, None)
                    global CURRENT
                    if CURRENT is game:
                        CURRENT = None
                self._json(200, {"ok": True})
                return
            self._json(404, {"error": "not found"})
        except ApiError as exc:
            self._json(exc.status, {"error": str(exc)})
        except Exception as exc:
            self._json(500, {"error": str(exc)})

    def _body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    def _json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path):
        if not path.is_file():
            self._json(404, {"error": "not found"})
            return
        kind = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "text/javascript; charset=utf-8",
            ".svg": "image/svg+xml",
        }.get(path.suffix, "application/octet-stream")
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _events(self, game):
        self.close_connection = False
        self.protocol_version = "HTTP/1.1"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def send(payload):
            if isinstance(payload, str):
                payload = payload.encode("utf-8")
            self.wfile.write(f"{len(payload):X}\r\n".encode("ascii"))
            self.wfile.write(payload)
            self.wfile.write(b"\r\n")
            self.wfile.flush()

        inbox = game.subscribe()
        try:
            send(b": " + b"x" * 4096 + b"\n\n")
            while True:
                try:
                    item = inbox.get(timeout=12)
                except queue.Empty:
                    send(b": ping\n\n")
                    continue
                if item is None:
                    break
                payload = b"data: " + json.dumps(item, separators=(",", ":")).encode("utf-8") + b"\n\n"
                send(payload)
            send(b"")
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
            pass
        finally:
            with game.lock:
                if inbox in game.subs:
                    game.subs.remove(inbox)


def wait_event(game, predicate, timeout):
    inbox = game.subscribe()
    deadline = time.monotonic() + timeout
    current = game.snapshot()
    if current and predicate(current):
        return current
    while time.monotonic() < deadline:
        try:
            event = inbox.get(timeout=0.2)
        except queue.Empty:
            continue
        if event and predicate(event):
            return event
    raise TimeoutError("timed out waiting for the engine")


def self_test():
    rows = catalog()
    target = next(row for row in rows if row["name"] == "Aster 1.4 captures")
    game = create_game({
        "mode": "play",
        "human": "white",
        "engineId": target["id"],
        "baseMs": 0,
        "incMs": 0,
        "movetime": 200,
        "threads": 1,
        "hashMb": 16,
        "multipv": 1,
    })
    try:
        state = wait_event(game, lambda event: event.get("type") == "state" and event.get("phase") in ("ready", "error"), 20)
        if state.get("phase") == "error":
            raise RuntimeError(state.get("message"))
        if "e2e4" not in state["legal"]:
            raise RuntimeError("starting moves were missing")
        game.move("e2e4", 0)
        state = wait_event(game, lambda event: event.get("type") == "state" and len(event.get("moves") or []) >= 2, 20)
        reply = state["moves"][1]
        if state["moves"][0]["san"] != "e4" or len(reply["uci"]) < 4:
            raise RuntimeError(f"unexpected game {state['moves']}")
        kept = state.get("evals") or []
        if len(kept) < 2 or not kept[1] or not kept[1].get("lines"):
            raise RuntimeError("the engine eval was not kept for replay")
        try:
            game.move("e2e5", len(state["moves"]))
            raise RuntimeError("an illegal move was accepted")
        except ApiError:
            pass
        game.takeback()
        if game.snapshot()["moves"]:
            raise RuntimeError("takeback left moves on the board")
        print(f"self-test ok: e4 {reply['san']} against {state['players']['black']['name']}", flush=True)
    finally:
        game.close()
        with GAMES_LOCK:
            GAMES.pop(game.id, None)


def serve(port, open_browser):
    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((HOST, port), Handler)
    url = f"http://{HOST}:{port}"
    print(f"Aster board at {url}", flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping", flush=True)
    finally:
        server.shutdown()
        with GAMES_LOCK:
            game = CURRENT
        if game:
            game.close()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Play the Aster engines on a local board")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    port = args.port
    for candidate in range(port, port + 10):
        try:
            serve(candidate, not args.no_browser)
            return
        except OSError as exc:
            if getattr(exc, "winerror", None) not in (10048,) and exc.errno not in (98, 48, 10048):
                raise
            print(f"port {candidate} is in use", flush=True)
    raise SystemExit("no open port")


if __name__ == "__main__":
    main()
