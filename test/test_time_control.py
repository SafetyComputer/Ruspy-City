"""The match clock, the deadline in the search and the recorded moves agree."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from time import perf_counter_ns
import unittest

from ruspy_city import Game

from arena import timed
from arena.report import summarize
from arena.replay_clock import check_calibration, replay, replay_empty
from arena.time_control import Clock, NS, check_times, play, position


class FixedPlayer:
    def __init__(self, w, h):
        self.game = Game(w, h)

    def __getattr__(self, name):
        return getattr(self.game, name)

    def search_timed(self, duration):
        result = self.game.search_analysis(1024)
        return result + (result[2],)


def ticks(*times):
    # Long gaps between calls represent adjudication and opponent-independent work.
    return iter(v for i, t in enumerate(times) for v in (i * 10**9, i * 10**9 + t)).__next__


class TimeControlTests(unittest.TestCase):
    def test_step_flag_before_any_action_and_prefix_excluded(self):
        clock = Clock(20, 400)
        pair = [play(FixedPlayer, FixedPlayer, [83], 0, side, clock,
                     ticks(20 * NS + 1)) for side in (0, 1)]
        for g in pair:
            self.assertEqual(g["timeout"], "Green")
            self.assertEqual(g["reason"], "step")
            self.assertEqual(g["Moves"], [83])
            self.assertEqual(g["nodes"], [0, 1024])
            self.assertEqual(g["depths"], [[], []])
            check_times(g, clock)
        report = summarize(pair, {"clock": asdict(clock)})
        self.assertEqual(report["time_stats"]["unaffected_pairs"], 0)
        self.assertIsNone(report["time_stats"]["candidate_score_without_flags"])
        self.assertEqual(report["candidate"]["moves"], 1)
        self.assertEqual(report["candidate"]["score_rate"], 0.5)

    def test_game_limit_per_player_and_exact_boundary(self):
        clock = Clock(20, 30)
        record = play(FixedPlayer, FixedPlayer, [], 0, 0, clock,
                      ticks(20 * NS, 11 * NS, 10 * NS + 1))
        self.assertEqual(record["timeout"], "Blue")
        self.assertEqual(record["reason"], "game")
        self.assertEqual(record["winner"], "Green")
        self.assertEqual(len(record["Moves"]), 2)
        self.assertEqual(record["turns"][-1][0], 10 * NS)
        self.assertEqual(record["seconds"], [0.030000001, 0.011])
        check_times(record, clock)
        for idx in range(5):
            bad = deepcopy(record)
            bad["turns"][0][idx] += 1
            with self.assertRaises(ValueError):
                check_times(bad, clock)
        bad = deepcopy(record)
        bad["turns"][-1][2] -= 1
        with self.assertRaises(ValueError):
            check_times(bad, clock)

    def test_long_game_reserve_and_inputs(self):
        clock = Clock(925, 18500)
        left = clock.game_ms * NS
        for ply in range(0, 84, 2):
            hard, request = clock.allowance(left, ply)
            self.assertGreater(request, 0)
            self.assertLessEqual(request, hard)
            self.assertLessEqual(hard, left)
            self.assertLessEqual(hard, 925 * NS)
            left -= request
        for args in [(0, 1), (1, -1), (True, 1), (1000, 500, -1)]:
            with self.assertRaises(ValueError):
                Clock(*args)
        for duration in (0, 86_400_000_000_001):
            with self.assertRaises(ValueError):
                Game(7, 7).search_timed(duration)

    def test_native_search_returns_legal_fallback_and_preserves_node_mode(self):
        g = position(Game, [83, 7])
        before = g.search_analysis(100_000)
        planes = g.get_state_planes()
        for duration in [1, 20 * NS, 150 * NS]:
            start = perf_counter_ns()
            a, score, chosen, nodes, full = g.search_timed(duration)
            elapsed = perf_counter_ns() - start
            self.assertIn(a, g.get_available_actions())
            self.assertGreater(nodes, 0)
            self.assertLess(abs(score), 29_916)
            self.assertIn(chosen, (full, full + 1))
            self.assertGreaterEqual(elapsed, duration)
        self.assertEqual(before, g.search_analysis(100_000))
        self.assertEqual(planes, g.get_state_planes())

    def test_reference_calibration_and_empty_trials(self):
        root = Path(__file__).resolve().parents[1] / "arena/clock-results"
        for name in ["standard", "recalibrated"]:
            calibration = json.loads((root / (name + ".json")).read_text(encoding="utf-8"))
            check_calibration(calibration)
            calibration["backtest"]["timeouts"] += 1
            with self.assertRaises(ValueError):
                check_calibration(calibration)
        empty = json.loads((root / "empty.json").read_text(encoding="utf-8"))
        self.assertEqual(sum(sum(c.values()) for c in replay_empty(empty).values()), 24)
        empty["runs"][0]["record"]["turns"][0][0] += 1
        with self.assertRaises(ValueError):
            replay_empty(empty)

    def test_timed_tournament_replays_and_refuses_overwrite(self):
        prefixes = timed.suite(Game, 7429, 4)
        self.assertEqual([len(p) % 2 for p in prefixes], [0, 1, 0, 1])
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "games"
            args = ({"a": FixedPlayer}, [("a", "a")], prefixes, Clock(1000, 20000), 2, out, {})
            report, = timed.tournament(*args)
            data = json.loads((out / "match-0/match.json").read_text())
            self.assertEqual(report["candidate"]["score_rate"], 0.5)
            self.assertEqual(report["timeouts"], 0)
            self.assertEqual(report["pairs"], 4)
            self.assertEqual(replay(data)["time_stats"], report["time_stats"])
            broken = deepcopy(data)
            broken["games"][0]["Moves"][-1] = 99
            with self.assertRaises(ValueError):
                replay(broken)
            for g in data["games"]:
                game = Game(7, 7)
                for a in g["Moves"]:
                    self.assertTrue(game.do_action(a, True))
                self.assertTrue(game.game_over())
                self.assertEqual(game.game_result()[0], g["winner"])
            with self.assertRaises(FileExistsError):
                timed.tournament(*args)
