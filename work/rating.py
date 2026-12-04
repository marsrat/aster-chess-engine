"""Paired short-clock UCI match runner. Only the test harness uses python-chess."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import random
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "toolchain"))
import chess
import chess.pgn

LINES = """
e4 e5 Nf3 Nc6 Bb5 a6
e4 e5 Nf3 Nc6 Bc4 Bc5
e4 e5 Nf3 Nc6 d4 exd4
e4 e5 Nf3 Nf6 Nxe5 d6
e4 e5 Nc3 Nf6 Bc4 Nc6
e4 c5 Nf3 d6 d4 cxd4 Nxd4
e4 c5 Nf3 Nc6 Bb5 g6
e4 c5 Nf3 e6 d4 cxd4 Nxd4
e4 c5 c3 Nf6 e5 Nd5
e4 e6 d4 d5 Nc3 Nf6
e4 e6 d4 d5 e5 c5
e4 e6 d4 d5 Nd2 c5
e4 c6 d4 d5 e5 Bf5
e4 c6 d4 d5 Nc3 dxe4 Nxe4
e4 d6 d4 Nf6 Nc3 g6
e4 d5 exd5 Qxd5 Nc3 Qa5
d4 d5 c4 e6 Nc3 Nf6
d4 d5 c4 c6 Nf3 Nf6
d4 d5 c4 dxc4 Nf3 Nf6
d4 Nf6 c4 e6 Nc3 Bb4
d4 Nf6 c4 e6 Nf3 b6
d4 Nf6 c4 g6 Nc3 d5
d4 Nf6 c4 g6 Nc3 Bg7
d4 Nf6 c4 c5 d5 e6
d4 Nf6 c4 c5 d5 b5
d4 f5 g3 Nf6 Bg2 g6
d4 d5 Bf4 Nf6 e3 c5
d4 Nf6 Nf3 g6 g3 Bg7
c4 e5 Nc3 Nf6 Nf3 Nc6
c4 c5 Nf3 Nf6 Nc3 Nc6
c4 Nf6 Nc3 e6 Nf3 d5
Nf3 d5 g3 Nf6 Bg2 c6
Nf3 Nf6 c4 g6 Nc3 Bg7
""".strip().splitlines()

def openings(count, seed, seen):
    rng = random.Random(seed)
    book = []
    while len(book) < count:
        lines = LINES[:]
        rng.shuffle(lines)
        for line in lines:
            b = chess.Board()
            for san in line.split():
                b.push_san(san)
            for _ in range(rng.randint(1, 4)):
                candidates = []
                for m in b.legal_moves:
                    kind = b.piece_type_at(m.from_square)
                    weight = 1
                    if b.is_castling(m):
                        weight = 6
                    elif b.is_capture(m):
                        target = b.piece_type_at(m.to_square) or chess.PAWN
                        if target < kind and b.is_attacked_by(not b.turn, m.to_square):
                            continue
                        weight = 3
                    elif kind in (chess.KNIGHT, chess.BISHOP):
                        if b.is_attacked_by(not b.turn, m.to_square):
                            continue
                        weight = 5 if chess.square_rank(m.from_square) in (0, 7) else 1
                    elif kind == chess.PAWN:
                        weight = 4 if 2 <= chess.square_file(m.to_square) <= 5 else 1
                    else:
                        continue
                    candidates.extend([m] * weight)
                if not candidates:
                    break
                b.push(rng.choice(candidates))
            key = " ".join(b.fen().split()[:4])
            if key in seen or b.is_game_over():
                continue
            seen.add(key)
            book.append((line, [m.uci() for m in b.move_stack], b.fen()))
            if len(book) == count:
                break
    return book

class Engine:
    def __init__(self, path, hash_mb, timeout, threads, overhead=0, environment=None):
        self.timeout = timeout
        self.proc = subprocess.Popen([str(path.resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, bufsize=1, encoding="utf-8", errors="replace", env=environment)
        self.lines = queue.Queue()
        def read():
            try:
                for line in self.proc.stdout:
                    self.lines.put(line.rstrip())
            finally:
                self.lines.put(None)
        threading.Thread(target=read, daemon=True).start()
        try:
            self.send("uci")
            lines = self.wait("uciok")
            self.name = next(s[8:] for s in lines if s.startswith("id name "))
            self.options = {s[12:s.index(" type ")] for s in lines if s.startswith("option name ") and " type " in s}
            self.elo_option = next((s for s in lines if s.startswith("option name UCI_Elo ")), "")
            if threads > 1 and "Threads" not in self.options:
                raise ValueError(f"{self.name} lacks the Threads setting")
            for key, value in [("Threads", threads), ("Hash", hash_mb), ("Move Overhead", overhead), ("Ponder", "false")]:
                if key in self.options: self.set(key, value)
            self.ready()
        except BaseException:
            self.close()
            raise

    def send(self, cmd):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def wait(self, prefix, timeout=None):
        reply = []
        deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"engine timed out waiting for {prefix}: {reply[-3:]}")
            try:
                line = self.lines.get(timeout=left)
            except queue.Empty as exc:
                raise TimeoutError(f"engine timed out waiting for {prefix}: {reply[-3:]}") from exc
            if line is None:
                raise RuntimeError(f"engine exited waiting for {prefix}: {reply[-3:]}")
            reply.append(line)
            if line.startswith(prefix):
                return reply

    def set(self, key, val):
        self.send(f"setoption name {key} value {val}")

    def ready(self):
        self.send("isready")
        self.wait("readyok")

    def new_game(self, anchor=None):
        if anchor is not None:
            if not {"UCI_Elo", "UCI_LimitStrength"}.issubset(self.options):
                raise ValueError(f"{self.name} lacks UCI rating controls")
            words = self.elo_option.split()
            if not int(words[words.index("min")+1]) <= anchor <= int(words[words.index("max")+1]):
                raise ValueError(f"rating {anchor} outside {self.elo_option}")
            self.set("UCI_LimitStrength", "true")
            self.set("UCI_Elo", anchor)
        self.send("ucinewgame")
        self.ready()

    def choose(self, command, ms):
        return self.timed_move(command, f"go movetime {ms}")[0]

    def timed_move(self, command, go, budget=None):
        self.send(command)
        start = time.perf_counter_ns()
        self.send(go)
        timeout = None if budget is None else max(self.timeout, budget / 1000 + 2)
        answer = self.wait("bestmove ", timeout)[-1]
        return answer.split()[1], (time.perf_counter_ns() - start) / 1_000_000

    def close(self):
        try:
            if self.proc.poll() is None:
                self.send("quit")
                self.proc.wait(timeout=3)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()
            self.proc.wait()

def game(players, args, opening, pair, anchor, candidate_white):
    for i, engine in enumerate(players):
        engine.new_game(anchor if i == 1 else None)
    b = chess.Board()
    for m in opening[1]: b.push_uci(m)
    tail = list(opening[1])
    origin = "startpos"
    outcome = None
    flag = None
    if args.clock:
        base_ms, increment = args.clock
        clocks = {chess.WHITE: float(base_ms), chess.BLACK: float(base_ms)}
    while b.ply() < args.ply_cap:
        # Checkmate, stalemate, material draws, and automatic draw rules.
        outcome = b.outcome()
        if outcome: break
        # Claim as soon as the current position qualifies.
        if b.is_fifty_moves() or b.is_repetition(3):
            outcome = chess.Outcome(chess.Termination.FIFTY_MOVES if b.halfmove_clock >= 100 else chess.Termination.THREEFOLD_REPETITION, None)
            break
        i = int(b.turn != candidate_white)
        cmd = "position " + origin + (" moves " + " ".join(tail) if tail else "")
        if args.clock:
            go = (f"go wtime {int(clocks[chess.WHITE])} btime {int(clocks[chess.BLACK])} "
                  f"winc {increment} binc {increment}")
            text, elapsed = players[i].timed_move(cmd, go, clocks[b.turn])
            if elapsed >= clocks[b.turn]:
                flag = b.turn
                break
            clocks[b.turn] += increment - elapsed
        else:
            text = players[i].choose(cmd, args.ms)
        move = b.parse_uci(text)
        reset = b.is_irreversible(move)
        b.push(move)
        if reset:
            origin = "fen " + b.fen(en_passant="fen")
            tail = []
        else:
            tail.append(text)
    if not outcome: outcome = b.outcome(claim_draw=True)
    reason = outcome.termination.name if outcome else "PLY_CAP"
    result = outcome.result() if outcome else "1/2-1/2"
    if flag is not None:
        reason = "TIME_FORFEIT"
        result = ("1/2-1/2" if b.has_insufficient_material(not flag)
                  else "0-1" if flag == chess.WHITE else "1-0")
    score = 0.5 if result == "1/2-1/2" else float((result == "1-0") == candidate_white)
    pgn = chess.pgn.Game.from_board(b)
    opponent_name = args.opponent_label or players[1].name
    if anchor is not None:
        opponent_name += f" {anchor}"
    names = [args.label or players[0].name, opponent_name]
    pgn.headers.update(Event="Paired UCI benchmark", Site="Local", Date=datetime.now(timezone.utc).strftime("%Y.%m.%d"),
                       Round=f"{pair+1}.{1 if candidate_white else 2}", White=names[int(not candidate_white)],
                       Black=names[int(candidate_white)], Result=result, Termination=reason,
                       TimeControl=f"{base_ms / 1000:g}+{increment / 1000:g}" if args.clock else "?",
                       Opening=opening[0], OpeningSeed=str(args.seed))
    if not args.clock:
        pgn.headers["MoveTimeMs"] = str(args.ms)
    return score, str(pgn), {"result": result, "candidate_white": candidate_white, "score": score, "ply": b.ply(), "termination": reason}

def run_batch(jobs, args, record):
    overhead = args.move_overhead if args.move_overhead is not None else 35 if args.clock else 0
    candidate_env, opponent_env = None, None
    if args.bucket_network or args.opponent_bucket_network or args.move_policy or args.opponent_move_policy:
        clean_env = os.environ.copy()
        clean_env.pop("ASTER_BUCKET_NETWORK", None)
        clean_env.pop("ASTER_BUCKET_MIN_PIECES", None)
        clean_env.pop("ASTER_MOVE_POLICY", None)

        def model_env(network, minimum_pieces, policy):
            env = clean_env.copy()
            if network:
                env["ASTER_BUCKET_NETWORK"] = str(network.resolve())
            if minimum_pieces is not None:
                env["ASTER_BUCKET_MIN_PIECES"] = str(minimum_pieces)
            if policy:
                env["ASTER_MOVE_POLICY"] = str(policy.resolve())
            return env

        candidate_env = model_env(args.bucket_network, args.bucket_min_pieces, args.move_policy)
        opponent_env = model_env(args.opponent_bucket_network, args.opponent_bucket_min_pieces,
                                 args.opponent_move_policy)
    candidate = Engine(args.engine, args.hash, args.timeout, args.engine_threads, overhead, candidate_env)
    try:
        opponent = Engine(args.opponent, args.hash, args.timeout, args.opponent_threads, overhead, opponent_env)
        try:
            for pair, opening, anchor in jobs:
                games = [game((candidate, opponent), args, opening, pair, anchor, white) for white in (True, False)]
                record(pair, opening, anchor, games)
        finally:
            opponent.close()
    finally:
        candidate.close()

def rating(rows, ab):
    observed = sum(sum(g["score"] for g in r["games"])/2 for r in rows)
    anchors = [(r["anchor"] or 0) for r in rows]
    def residual(elo, z):
        probs = [1/(1 + 10 ** ((a-elo)/400)) for a in anchors]
        return sum(probs) - observed + z * math.sqrt(sum(p*(1-p) for p in probs))
    def solve(z):
        # Score test with one independent observation (the fractional pair
        # result) per opening. Bernoulli variance bounds the variance of
        # any pair score in [0, 1], even with perfectly correlated games.
        lo, hi = min(anchors)-6000, max(anchors)+6000
        if observed == 0 and z >= 0 or observed == len(rows) and z <= 0:
            return None
        for _ in range(80):
            mid = (lo+hi)/2
            if residual(mid,z) < 0: lo = mid
            else: hi = mid
        return round((lo+hi)/2, 1)
    return {"scale": "candidate minus opponent" if ab else "Stockfish UCI_Elo setting equivalent",
            "estimate": solve(0), "lower95": solve(1.959964), "upper95": solve(-1.959964),
            "interval": "Approximate conservative pair-level score interval; null denotes an unbounded endpoint"}

def summary(rows, ab):
    scores = [g["score"] for r in rows for g in r["games"]]
    return {"pairs": len(rows), "games":len(scores), "W":scores.count(1), "D":scores.count(.5), "L":scores.count(0),
            "points_per_game":round(sum(scores)/len(scores),5), "elo":rating(rows, ab),
            "ply_cap_draws":sum(g["termination"]=="PLY_CAP" for r in rows for g in r["games"])}


@contextmanager
def output_lock(path):
    with path.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another match is writing {path}") from exc
        yield


def checkpoint(path, report):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(path)


def recover_checkpoint(json_file, pgn_file, jobs, meta):
    state = json.loads(json_file.read_text(encoding="utf-8"))
    irrelevant = {"out", "engine", "opponent", "workers"}
    if "schedule_sha256" not in state["conditions"]:
        irrelevant.add("schedule_sha256")  # Older checkpoints still verify every committed opening.
    changed = [key for key, value in meta.items()
               if key not in irrelevant and state["conditions"].get(key) != value]
    if changed:
        raise ValueError(f"Resume conditions differ for {', '.join(changed)}")
    planned = {index + 1: (opening, anchor) for index, opening, anchor in jobs}
    completed, expected = set(), {}
    for pair in state["rows"]:
        number = pair["pair"]
        opening, anchor = planned[number]
        if (number in completed or pair["start_fen"] != opening[2] or pair["anchor"] != anchor
                or pair["opening_moves"] != opening[1]
                or {game["candidate_white"] for game in pair["games"]} != {True, False}
                or len(pair["games"]) != 2):
            raise ValueError(f"Invalid saved opening pair {number}")
        completed.add(number)
        expected.update({f"{number}.{1 if game['candidate_white'] else 2}": (game, opening[1])
                         for game in pair["games"]})
    saved = []
    with pgn_file.open(encoding="utf-8") as pgn:
        while expected:
            game = chess.pgn.read_game(pgn)
            if game is None:
                raise ValueError("The PGN is missing a committed game")
            label = game.headers["Round"]
            if label not in expected:
                raise ValueError(f"Unexpected PGN round {label} before the committed games ended")
            record, opening = expected.pop(label)
            moves = list(game.mainline_moves())
            result = game.headers["Result"]
            score = 0.5 if result == "1/2-1/2" else int((result == "1-0") == record["candidate_white"])
            if (game.errors or record["result"] != game.headers["Result"] or len(moves) != record["ply"]
                    or score != record["score"] or opening != [move.uci() for move in moves[:len(opening)]]):
                raise ValueError(f"PGN does not match the checkpoint for round {label}")
            saved.append(str(game))
    if len(saved) != state["games"] or len(completed) != state["pairs"]:
        raise ValueError("Checkpoint game totals do not match its opening pairs")
    # Work interrupted after the PGN flush may leave games not yet committed.
    temporary = pgn_file.with_suffix(".pgn.resume.tmp")
    temporary.write_text("".join(game + "\n\n" for game in saved), encoding="utf-8")
    temporary.replace(pgn_file)
    pending = [job for job in jobs if job[0] + 1 not in completed]
    workers = state.get("worker_counts", [state["conditions"]["workers"]])
    return state["rows"], pending, state.get("elapsed_seconds", 0), workers


def play_match(args, scales, jobs, pgn_file, json_file, meta):
    row_lock = threading.Lock()
    started = time.monotonic()
    if args.resume:
        rows, jobs, elapsed, workers_used = recover_checkpoint(json_file, pgn_file, jobs, meta)
        print(f"Resuming after {len(rows)}/{args.pairs} pairs", flush=True)
    else:
        rows, elapsed, workers_used = [], 0, []
        pgn_file.write_text("", encoding="utf-8")
        checkpoint(json_file, {"pairs": 0, "games": 0, "conditions": meta, "rows": []})
    workers_used = sorted(set(workers_used) | {args.workers})
    with pgn_file.open("a", encoding="utf-8") as pgn:
        def record(i, op, anchor, matches):
            with row_lock:
                for _, game_text, _ in matches:
                    print(game_text, file=pgn, end="\n\n")
                pgn.flush()
                rows.append({"pair": i+1, "anchor": anchor, "start_fen": op[2],
                             "opening_moves": op[1], "games": [match[2] for match in matches]})
                ordered = sorted(rows, key=lambda row: row["pair"])
                groups = {str(level): summary(subset, args.ab) for level in scales
                          if (subset := [row for row in rows if row["anchor"] == level])}
                report = {**summary(ordered, args.ab), "conditions": meta, "by_anchor": groups,
                          "worker_counts": workers_used,
                          "elapsed_seconds": round(elapsed + time.monotonic() - started, 1), "rows": ordered}
                checkpoint(json_file, report)
                print(f"{len(rows)}/{args.pairs} pairs | {report['W']}W {report['D']}D {report['L']}L | {report['points_per_game']:.3f} P/G | {report['elapsed_seconds']:.1f}s", flush=True)
        if jobs:
            workers = min(args.workers, len(jobs))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(run_batch, jobs[i::workers], args, record) for i in range(workers)]
                for future in as_completed(futures):
                    future.result()
    print(json.dumps(summary(rows, args.ab), indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--opponent", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ab", action="store_true")
    mode.add_argument("--anchors", help="Comma-separated UCI_Elo settings")
    p.add_argument("--pairs", type=int, default=24)
    p.add_argument("--workers", type=int, default=6)
    timing = p.add_mutually_exclusive_group()
    timing.add_argument("--ms", type=int, default=30)
    timing.add_argument("--clock", type=int, nargs=2, metavar=("BASE_MS", "INC_MS"),
                        help="Use a game clock and measure each engine's wall time")
    p.add_argument("--hash", type=int, default=8)
    p.add_argument("--engine-threads", type=int, default=1)
    p.add_argument("--opponent-threads", type=int, default=1)
    p.add_argument("--ply-cap", type=int, default=300)
    p.add_argument("--timeout", type=int, default=40)
    p.add_argument("--seed", type=int, default=41917)
    p.add_argument("--out", type=Path, required=True, help="Output stem for PGN and JSON")
    p.add_argument("--resume", action="store_true", help="Continue only the uncommitted pairs of this run")
    p.add_argument("--exclude", type=Path, action="append", default=[], help="Exclude starting FENs in an earlier result JSON")
    p.add_argument("--label")
    p.add_argument("--opponent-label")
    p.add_argument("--move-overhead", type=int, help="Set the same UCI Move Overhead on both engines")
    p.add_argument("--bucket-network", type=Path, help="Load this frozen bucket network in Aster only")
    p.add_argument("--bucket-min-pieces", type=int, help="Use the bucket network at or above this piece count")
    p.add_argument("--opponent-bucket-network", type=Path, help="Load this frozen bucket network in the opponent")
    p.add_argument("--opponent-bucket-min-pieces", type=int, help="Minimum piece count for the opponent's network")
    p.add_argument("--move-policy", type=Path, help="Load this frozen quiet-move policy in Aster")
    p.add_argument("--opponent-move-policy", type=Path, help="Load this frozen quiet-move policy in the opponent")
    args = p.parse_args()
    if args.clock and (args.clock[0] < 1 or args.clock[1] < 0):
        p.error("the game clock requires positive base time and a nonnegative increment")
    if args.move_overhead is not None and not 0 <= args.move_overhead <= 5000:
        p.error("--move-overhead must be between 0 and 5000 ms")
    if args.bucket_min_pieces is not None and (not args.bucket_network or not 4 <= args.bucket_min_pieces <= 32):
        p.error("--bucket-min-pieces requires a bucket network and a value from 4 to 32")
    if args.opponent_bucket_min_pieces is not None and (
            not args.opponent_bucket_network or not 4 <= args.opponent_bucket_min_pieces <= 32):
        p.error("--opponent-bucket-min-pieces requires an opponent network and a value from 4 to 32")
    if min(args.pairs, args.workers, args.ms, args.hash, args.timeout,
           args.engine_threads, args.opponent_threads) < 1 or args.ply_cap < 30:
        p.error("positive limits and a ply cap of at least 30 required")
    scales = [None] if args.ab else [int(s) for s in args.anchors.split(",")]
    seed = random.Random(args.seed + 11)
    excluded = {" ".join(row["start_fen"].split()[:4]) for file in args.exclude for row in json.loads(file.read_text())["rows"]}
    starts = openings(args.pairs,args.seed,excluded)
    assignment = [scales[i%len(scales)] for i in range(args.pairs)]
    seed.shuffle(assignment)
    jobs = [(i, starts[i], assignment[i]) for i in range(args.pairs)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pgn_file = Path(str(args.out) + ".pgn")
    json_file = Path(str(args.out) + ".json")
    models = ("bucket_network", "opponent_bucket_network", "move_policy", "opponent_move_policy")
    optional = models + ("bucket_min_pieces", "opponent_bucket_min_pieces", "move_overhead")
    meta = {k: str(v) if isinstance(v, Path) else [str(x) for x in v] if k == "exclude" else v
            for k, v in vars(args).items()
            if k != "resume" and (k not in optional or v is not None)}
    if tuning := os.environ.get("ASTER_SEARCH_TUNING"):
        meta["search_tuning"] = tuning
    meta["schedule_sha256"] = hashlib.sha256(json.dumps(jobs, separators=(",", ":")).encode()).hexdigest()
    for label, path in [("engine_sha256",args.engine),("opponent_sha256",args.opponent)]:
        with path.open("rb") as binary:
            meta[label] = hashlib.file_digest(binary,"sha256").hexdigest()
    for kind in models:
        if path := getattr(args, kind):
            with path.open("rb") as binary:
                meta[f"{kind}_sha256"] = hashlib.file_digest(binary, "sha256").hexdigest()
    with output_lock(Path(str(args.out) + ".lock")):
        play_match(args, scales, jobs, pgn_file, json_file, meta)

if __name__ == "__main__": main()
