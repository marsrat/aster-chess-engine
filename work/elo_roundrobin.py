"""Round-robin Elo for every unique Aster binary.

Ratings are maximum-likelihood logistic Elo, anchored so Aster 1.0 is 0.
Each pairing plays the same two openings with colors reversed. Identical
binaries are rated once; the report lists the other paths that match them.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "toolchain"))
import chess
import rating

# Keep instrumented builds from mixing profile logs into the match output.
_popen = rating.subprocess.Popen

def _quiet_popen(*args, **kwargs):
    kwargs.setdefault("stderr", subprocess.DEVNULL)
    return _popen(*args, **kwargs)

rating.subprocess.Popen = _quiet_popen

# One row per distinct binary. Later paths are copies with the same hash.
ENGINES = [
    ("Aster 1.0", "aster-baseline/aster.exe", ["archive-check/Aster/aster.exe"]),
    ("Aster 1.1", "aster-v11/aster.exe", ["archive-check-1.1/Aster/aster.exe"]),
    ("Aster 1.2", "aster-v12/aster.exe", ["archive-check-1.2/Aster/aster.exe"]),
    ("Aster 1.2 build", "build/aster.exe", []),
    ("Aster 1.2 parallel", "v13-parallel/aster.exe", []),
    ("Aster 1.3", "v13-stage/aster.exe", ["../outputs/Aster/aster.exe", "archive-check-1.3/Aster/aster.exe"]),
    ("Aster 1.3 stage build", "v13-stage-build/aster.exe", []),
    ("Aster 1.3 search", "v14-search/aster.exe", []),
    ("Aster 1.3 speed", "v14-speed/baseline/aster.exe", []),
    ("Aster 1.3 profile", "v14-speed/profile/aster.exe", []),
    ("Aster 1.3 eval net", "v17-eval/aster.exe", []),
    ("Aster 1.3 policy", "v17-policy/aster.exe", []),
    ("Aster 1.3 search preview", "v18-preview/aster.exe", ["archive-check-search-preview/Aster-Search-Preview/aster.exe"]),
    ("Aster 1.3 preview build", "v18-preview-build/aster.exe", []),
    ("Aster 1.4 smp", "v17-smp/aster.exe", []),
    ("Aster 1.4 release", "v18-release/aster.exe", [
        "v18-integrated/aster.exe",
        "../outputs/Aster-1.4-Preview/Aster-1.4-Preview/aster.exe",
        "archive-check-search-preview/Aster-1.4-Preview/aster.exe",
    ]),
    ("Aster 1.4 integrated build", "v18-integrated-build/aster.exe", []),
    ("Aster 1.4 early build", "../outputs/Aster/build/aster.exe", []),
    ("Aster 1.4 lock", "v18-lock/aster.exe", []),
    ("Aster 1.4 clock", "v18-clock/aster.exe", []),
    ("Aster 1.4 clock order", "v19-clock-order/aster.exe", []),
    ("Aster 1.4 qprune", "v19-qprune/aster.exe", []),
    ("Aster 1.4 continuation", "v19-continuation/aster.exe", []),
    ("Aster 1.4 qchecks", "v19-qchecks/aster.exe", []),
    ("Aster 1.4 root", "v19-root/aster.exe", []),
    ("Aster 1.4 correction", "v19-correction/aster.exe", []),
    ("Aster 1.4 checks", "v20-checks/aster.exe", []),
    ("Aster 1.4 eval fit", "v20-eval/aster.exe", []),
    ("Aster 1.4 combined", "v20-combined/aster.exe", []),
    ("Aster 1.4 combined build", "v20-combined-build/aster.exe", []),
    ("Aster 1.4 clock v21", "v21-clock/aster.exe", []),
    ("Aster 1.4 threat", "v21-threat/aster.exe", []),
    ("Aster 1.4 captures", "v22-captures/aster.exe", []),
]

LN10 = math.log(10)
ELO_SCALE = 400 / LN10


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def solve(matrix, vector):
    size = len(vector)
    rows = [row[:] + [vector[i]] for i, row in enumerate(matrix)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(rows[row][col]))
        rows[col], rows[pivot] = rows[pivot], rows[col]
        scale = rows[col][col]
        if abs(scale) < 1e-18:
            raise RuntimeError("singular Elo system")
        for col2 in range(col, size + 1):
            rows[col][col2] /= scale
        for row in range(size):
            if row == col:
                continue
            factor = rows[row][col]
            if factor == 0:
                continue
            for col2 in range(col, size + 1):
                rows[row][col2] -= factor * rows[col][col2]
    return [rows[i][size] for i in range(size)]


def fit(count, games):
    """Logistic Elo. games are (winner_index, loser_index, score_for_first). Engine 0 is fixed at 0."""
    theta = [0.0] * count
    free = list(range(1, count))
    # Weak prior so an all-win engine stays finite. It moves a normal result by about 1 Elo.
    prior = 1 / (4.605 ** 2)
    for _ in range(40):
        gradient = [0.0] * count
        hessian = [[0.0] * count for _ in range(count)]
        for left, right, score in games:
            gap = theta[left] - theta[right]
            if gap >= 0:
                prob = 1 / (1 + math.exp(-gap))
            else:
                prob = math.exp(gap) / (1 + math.exp(gap))
            prob = min(max(prob, 1e-9), 1 - 1e-9)
            weight = prob * (1 - prob)
            gradient[left] += score - prob
            gradient[right] += prob - score
            hessian[left][left] -= weight
            hessian[right][right] -= weight
            hessian[left][right] += weight
            hessian[right][left] += weight
        for index in free:
            gradient[index] -= prior * theta[index]
            hessian[index][index] -= prior
        system = [[hessian[i][j] for j in free] for i in free]
        step = solve(system, [gradient[i] for i in free])
        for index, delta in zip(free, step):
            theta[index] -= delta
        if max(abs(delta) for delta in step) < 1e-9:
            break
    ratings = [value * ELO_SCALE for value in theta]
    system = [[hessian[i][j] for j in free] for i in free]
    covariance = [[0.0] * count for _ in range(count)]
    for column, index in enumerate(free):
        unit = [0.0] * len(free)
        unit[column] = 1.0
        solution = solve(system, unit)
        for row, other in enumerate(free):
            covariance[other][index] = -solution[row] * ELO_SCALE * ELO_SCALE
    error = [0.0 if covariance[i][i] < 0 else math.sqrt(covariance[i][i]) for i in range(count)]
    return ratings, error


def self_check():
    games = [(0, 1, 1.0)] * 750 + [(0, 1, 0.0)] * 250
    ratings, error = fit(2, games)
    # 75% is +190.85 Elo. The anchor is engine 0.
    if abs(ratings[1] + 190.85) > 3:
        raise RuntimeError(f"Elo fit failed self-check: {ratings} se {error}")


def play(white, black, moves, ms, ply_cap):
    white.new_game()
    black.new_game()
    board = chess.Board()
    for move in moves:
        board.push_uci(move)
    tail = list(moves)
    origin = "startpos"
    players = {chess.WHITE: white, chess.BLACK: black}
    while board.ply() < ply_cap:
        outcome = board.outcome()
        if outcome:
            return outcome.result(), outcome.termination.name, board.ply()
        if board.is_fifty_moves() or board.is_repetition(3):
            reason = "FIFTY_MOVES" if board.halfmove_clock >= 100 else "THREEFOLD_REPETITION"
            return "1/2-1/2", reason, board.ply()
        command = "position " + origin + (" moves " + " ".join(tail) if tail else "")
        try:
            text = players[board.turn].choose(command, ms)
            move = board.parse_uci(text)
        except Exception as exc:
            result = "0-1" if board.turn == chess.WHITE else "1-0"
            return result, f"FAULT:{type(exc).__name__}", board.ply()
        irreversible = board.is_irreversible(move)
        board.push(move)
        if irreversible:
            origin = "fen " + board.fen(en_passant="fen")
            tail = []
        else:
            tail.append(text)
    outcome = board.outcome(claim_draw=True)
    if outcome:
        return outcome.result(), outcome.termination.name, board.ply()
    return "1/2-1/2", "PLY_CAP", board.ply()


def pairing_openings(book, left, right):
    first = (left * 3 + right) % len(book)
    second = (first + 1 + (left + right) % (len(book) - 1)) % len(book)
    return book[first], book[second]


def run_pairing(specs, book, left, right, ms, ply_cap, hash_mb, timeout, n_openings=2):
    openings = pairing_openings(book, left, right)[:n_openings]
    last_error = None
    for _ in range(2):
        engines = []
        try:
            engines = [rating.Engine(Path(specs[index][1]), hash_mb, timeout, 1) for index in (left, right)]
            games = []
            for opening in openings:
                for left_is_white in (True, False):
                    white, black = (engines[0], engines[1]) if left_is_white else (engines[1], engines[0])
                    result, reason, ply = play(white, black, opening[1], ms, ply_cap)
                    games.append({
                        "white": left if left_is_white else right,
                        "result": result,
                        "termination": reason,
                        "ply": ply,
                        "opening": opening[0],
                    })
            return games
        except Exception as exc:
            last_error = exc
        finally:
            for engine in engines:
                engine.close()
    raise last_error


def score_for(game, index):
    if game["result"] == "1/2-1/2":
        return 0.5
    white_win = game["result"] == "1-0"
    return float(white_win == (game["white"] == index))


def standings(specs, rows):
    games = []
    totals = [[0, 0, 0, 0.0] for _ in specs]  # W D L points
    for row in rows:
        for game in row["games"]:
            for index in (row["left"], row["right"]):
                score = score_for(game, index)
                if score == 1:
                    totals[index][0] += 1
                elif score == 0:
                    totals[index][2] += 1
                else:
                    totals[index][1] += 1
                totals[index][3] += score
            games.append((row["left"], row["right"], score_for(game, row["left"])))
    ratings, error = fit(len(specs), games)
    order = sorted(range(len(specs)), key=lambda index: ratings[index], reverse=True)
    table = []
    for rank, index in enumerate(order, start=1):
        wins, draws, losses, points = totals[index]
        played = wins + draws + losses
        table.append({
            "rank": rank,
            "name": specs[index][0],
            "elo": round(ratings[index], 1),
            "lower95": round(ratings[index] - 1.96 * error[index], 1),
            "upper95": round(ratings[index] + 1.96 * error[index], 1),
            "games": played,
            "W": wins,
            "D": draws,
            "L": losses,
            "score": round(points / played, 4) if played else None,
            "binary": specs[index][1],
            "same_binary": specs[index][2],
        })
    return table


def main():
    self_check()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "elo-roundrobin")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--ms", type=int, default=50)
    parser.add_argument("--hash", type=int, default=16)
    parser.add_argument("--ply-cap", type=int, default=200)
    parser.add_argument("--timeout", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--openings", type=int, default=8)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--fast", action="store_true",
                        help="Finish with two-game matches among the versions the early field could not separate")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    specs = []
    for name, path, copies in ENGINES:
        binary = (HERE / path).resolve()
        if not binary.exists():
            raise SystemExit(f"missing {binary}")
        aliases = []
        for copy in copies:
            other = (HERE / copy).resolve()
            if not other.exists():
                raise SystemExit(f"missing alias {other}")
            if sha256(other) != sha256(binary):
                raise SystemExit(f"{other} is not the same binary as {binary}")
            aliases.append(str(other))
        specs.append((name, str(binary), aliases))

    book_path = args.out / "book.json"
    if book_path.exists():
        book = [tuple(row) for row in json.loads(book_path.read_text(encoding="utf-8"))]
    else:
        book = rating.openings(args.openings, args.seed, set())
        book_path.write_text(json.dumps(book), encoding="utf-8")
    if len(book) != args.openings:
        raise SystemExit(f"book has {len(book)} openings, expected {args.openings}")

    log_path = args.out / "games.jsonl"
    done = set()
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if line:
                row = json.loads(line)
                done.add((row["left"], row["right"]))
    # Versions whose results against Aster 1.0 through 1.3 speed were too similar to place.
    # Two colors of one opening is enough once that gauntlet is already saved.
    cluster = {12, 13, 15, 16, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32}
    if args.fast:
        pending = [(left, right) for left in sorted(cluster) for right in sorted(cluster)
                   if right > left and (left, right) not in done]
        n_openings = 1
    else:
        pending = [(left, right) for left in range(len(specs)) for right in range(left + 1, len(specs))
                   if (left, right) not in done]
        n_openings = 2
    if args.max_pairs:
        pending = pending[:args.max_pairs]
    meta = {
        "ms": args.ms, "hash": args.hash, "threads": 1, "ply_cap": args.ply_cap,
        "openings": args.openings, "seed": args.seed, "engines": [row[0] for row in specs],
        "anchor": specs[0][0],
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{len(pending)} pairings to play, {len(done)} already done, {args.workers} workers", flush=True)

    lock = threading.Lock()
    started = time.perf_counter()
    failures = []

    def finish(pair, games=None, error=None):
        with lock:
            if games is not None:
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"left": pair[0], "right": pair[1], "games": games}) + "\n")
            else:
                failures.append({"left": pair[0], "right": pair[1], "error": str(error)})
            finished = 0
            if log_path.exists():
                finished = sum(1 for line in log_path.read_text(encoding="utf-8").splitlines() if line)
            elapsed = time.perf_counter() - started
            print(f"{finished}/{len(done)+len(pending)} {specs[pair[0]][0]} vs {specs[pair[1]][0]} "
                  f"{'error ' + str(error) if error else 'ok'} {elapsed/60:.1f}m", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run_pairing, specs, book, left, right, args.ms, args.ply_cap, args.hash, args.timeout, n_openings): (left, right)
            for left, right in pending
        }
        for future in as_completed(futures):
            pair = futures[future]
            try:
                finish(pair, games=future.result())
            except Exception as exc:
                finish(pair, error=exc)

    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
    table = standings(specs, rows)
    report = {"conditions": meta, "failures": failures, "standings": table}
    (args.out / "standings.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("STANDINGS", flush=True)
    print(f"{'Rk':>3} {'Elo':>7} {'95% range':>16} {'W':>4} {'D':>4} {'L':>4}  Version")
    for row in table:
        span = f"{row['lower95']:+.0f}..{row['upper95']:+.0f}"
        print(f"{row['rank']:3} {row['elo']:7.1f} {span:>16} {row['W']:4} {row['D']:4} {row['L']:4}  {row['name']}")


if __name__ == "__main__":
    main()
