"""Wall-clock budgets for deterministic, single-threaded players."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import median
from threading import Barrier
from time import perf_counter_ns


def position(factory, prefix):
    game = factory(7, 7)
    for action in prefix:
        if game.game_over() or not game.do_action(action, True):
            raise ValueError("Illegal opening")
    if game.game_over():
        raise ValueError("Terminal opening")
    return game


def calibrate(reference, jobs, rounds=6):
    """Time actual 4M-node searches on archived positions at match concurrency."""
    if min(jobs, rounds) < 1:
        raise ValueError("positive jobs and rounds required")
    path = Path(__file__).parent / "results/v3/holdout-150k.json"
    games = json.loads(path.read_text(encoding="utf-8"))["games"]
    barrier = Barrier(jobs, timeout=90)
    cap = 4_000_000

    def sample(slot):
        records = []
        for r in range(rounds + 1):
            i = r * jobs + slot
            moves = games[i % len(games)]["Moves"]
            ply = min(10 + (i * 7) % 15, len(moves) - 1)
            game = position(reference, moves[:ply])
            barrier.wait()
            start = perf_counter_ns()
            _, _, depth, nodes = game.search_analysis(cap)
            elapsed = perf_counter_ns() - start
            if r:
                records.append(dict(index=i % len(games), ply=ply, nodes=nodes,
                                    ns=elapsed, depth=depth, batch=r))
        return records

    with ThreadPoolExecutor(jobs) as pool:
        rows = [row for group in pool.map(sample, range(jobs)) for row in group]
    full = [r["ns"] for r in rows if r["nodes"] == cap]
    if len(full) < len(rows) / 2:
        raise RuntimeError("Insufficient full searches to set a clock")
    step_ms = max(1, round(median(full) / 1_000_000))
    return dict(reference_nodes=cap, jobs=jobs, full=len(full), step_ms=step_ms,
                game_ms=20 * step_ms, samples=rows)


NS = 1_000_000
COLORS = ("Blue", "Green")


@dataclass(frozen=True)
class Clock:
    step_ms: int
    game_ms: int
    guard_ms: int = 8

    def __post_init__(self):
        if type(self.guard_ms) is not int or not 0 <= self.guard_ms <= 86_400_000:
            raise ValueError("Invalid safety margin")
        if any(type(n) is not int or not 1 <= n <= 86_400_000
               for n in (self.step_ms, self.game_ms)):
            raise ValueError("Choose a positive millisecond limit of at most one day")

    def allowance(self, left_ns, ply):
        """A hard deadline and a common, conservative think-time target."""
        hard = min(self.step_ms * NS, left_ns)
        # Initially plan to play until move 42, retaining a reserve for long
        # games. Near the end the number of edges is an absolute upper bound.
        moves = min((85 - ply) // 2, max(3, (43 - ply) // 2))
        target = min(hard, left_ns // moves)
        # Leave time for deallocation, clock polling and interpreter re-entry.
        reserve = min(target // 4, max(self.guard_ms * NS, target // 30))
        return hard, max(1, target - reserve)


def play(candidate, baseline, prefix, index, side, control, now=perf_counter_ns):
    engines = [position(candidate, prefix), position(baseline, prefix)]
    moves = list(prefix)
    spent = [0, 0]
    visits = [0, 0]
    depths = [[], []]
    turns = []
    while not engines[0].game_over():
        ply = len(moves)
        if ply >= 84:
            raise RuntimeError("Nonterminal position after 84 walls")
        color = ply % 2
        player = engines[color ^ side]
        remaining = control.game_ms * NS - spent[color]
        hard, requested = control.allowance(remaining, ply)
        start = now()
        answer = player.search_timed(requested)
        elapsed = now() - start
        action, score, depth, nodes, complete = answer
        if elapsed < 0 or min(nodes, complete) < 1 or not complete <= depth <= complete + 1:
            raise RuntimeError("Bad clock or invalid native search statistics")
        turns.append([hard, requested, elapsed, nodes, depth, complete, score])
        spent[color] += elapsed
        visits[color] += nodes
        # A late action is never applied, even if it would have won.
        if elapsed > hard:
            winner = COLORS[1 - color]
            result = dict(timeout=COLORS[color], reason="game" if hard == remaining else "step")
            break
        depths[color].append(depth)
        for game in engines:
            if not game.do_action(action, True):
                raise RuntimeError(f"Illegal move {action} after {moves}")
        moves.append(action)
        if engines[0].game_over() != engines[1].game_over():
            raise RuntimeError("Engines disagree on termination")
    else:
        winner, score = engines[0].game_result()
        if (winner, score) != engines[1].game_result():
            raise RuntimeError("Inconsistent final score")
        result = dict(score=list(score))
    return dict(opening=index, prefix=list(prefix), Moves=moves, search_color=COLORS[side],
                winner=winner, result="D" if winner == "Draw" else "W" if winner == COLORS[side] else "L",
                seconds=[n / 1e9 for n in spent], nodes=visits, depths=depths, turns=turns, **result)


def check_times(record, control):
    """Recompute both clocks from the per-turn log, including late attempts."""
    start = len(record["prefix"])
    count = len(record["Moves"]) - start
    rows = record["turns"]
    if "timeout" not in record and ("score" not in record or "reason" in record):
        raise ValueError("Missing board result")
    if not rows or len(rows) != count + int("timeout" in record):
        raise ValueError("Bad number of attempts")
    spent, nodes, depths = [0, 0], [0, 0], [[], []]
    for i, row in enumerate(rows):
        if len(row) != 7 or not all(type(n) is int for n in row):
            raise ValueError("Bad trace")
        hard, target, elapsed, used, depth, complete, _ = row
        ply = start + i
        color = ply % 2
        left = control.game_ms * NS - spent[color]
        if ply >= 84 or elapsed < 0 or min(used, complete) < 1 or not complete <= depth <= complete + 1 or (
                hard, target) != control.allowance(left, ply):
            raise ValueError("Invalid time control")
        spent[color] += elapsed
        nodes[color] += used
        if i < count:
            depths[color].append(depth)
            if elapsed > hard:
                raise ValueError("Late action applied")
        elif (elapsed <= hard or record["timeout"] != COLORS[color]
              or record["winner"] != COLORS[1 - color]
              or record["reason"] != ("game" if hard == left else "step")
              or "score" in record):
            raise ValueError("Incorrect adjudication")
    if (nodes != record["nodes"] or depths != record["depths"]
            or [n / 1e9 for n in spent] != record["seconds"]):
        raise ValueError("Trace totals disagree")


def backtest(reference, calibration, control):
    """Replay calibration positions with actual deadlines at the same concurrency."""
    path = Path(__file__).parent / "results/v3/holdout-150k.json"
    games = json.loads(path.read_text(encoding="utf-8"))["games"]
    jobs = calibration["jobs"]
    samples = calibration["samples"]
    barrier = Barrier(jobs, timeout=90)
    # Replay one fixed allowance. Under the standard bank this is the step cap.
    hard, request = control.allowance(control.game_ms * NS, 12)

    def replay(slot):
        rows = []
        for row in samples[slot * len(samples) // jobs:(slot + 1) * len(samples) // jobs]:
            moves = games[row["index"]]["Moves"][:row["ply"]]
            g = position(reference, moves)
            barrier.wait()
            start = perf_counter_ns()
            action, score, depth, nodes, full = g.search_timed(request)
            elapsed = perf_counter_ns() - start
            if action not in g.get_available_actions() or not 1 <= full <= depth <= full + 1:
                raise RuntimeError("Invalid clock replay")
            rows.append(dict(index=row["index"], ply=row["ply"], ns=elapsed, score=score,
                             nodes=nodes, selected=depth, completed=full, action=action))
        return rows

    if not samples or len(samples) % jobs:
        raise ValueError("A complete batch per worker is required")
    with ThreadPoolExecutor(jobs) as pool:
        records = [r for group in pool.map(replay, range(jobs)) for r in group]
    full = [r for r, old in zip(records, samples, strict=True)
            if old["nodes"] == calibration["reference_nodes"] and r["ns"] >= request]
    return dict(hard_ns=hard, request_ns=request, timeouts=sum(r["ns"] > hard for r in records),
                full=len(full), median_nodes=median(r["nodes"] for r in full) if full else None,
                median_ns=median(r["ns"] for r in full) if full else None, samples=records)
