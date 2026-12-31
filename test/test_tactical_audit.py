"""Tests for bounded-loss fallback, selective variants and the tactical suite."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ruspy_city import Game
from arena.position_dataset import HERE, identity
from arena.rescue_audit import defence_map
from arena.time_control import position
from arena.turning_points import trace
from arena.tactical_audit import POLICIES, adjudicate, check_move, prove, summarize, trial


def example():
    path = HERE / "strategy-results/points.jsonl"
    return json.loads(path.read_text(encoding="utf-8").splitlines()[56])["moves"]


class DeadlineTests(unittest.TestCase):
    def test_independent_defence_checks(self):
        g = position(Game, example())
        self.assertFalse(check_move(g, "defence", 76, 0))
        self.assertTrue(check_move(g, "defence", 62, 0))

    def test_deadline_miss_still_wins(self):
        # This move misses the nine-ply target. Its longer win is independently provable.
        case = json.loads((HERE / "reduction-results/longer-win.json").read_text(encoding="utf-8"))
        row = adjudicate(case, 1500000)
        self.assertEqual(row["best"], 1)
        self.assertEqual(row["results"][99]["outcome"], 1)
        self.assertEqual(row["results"][99]["policies"], ["base", "sparse", "contour"])
        self.assertTrue(row["results"][99]["attempts"][11][0])

    def test_missed_defence_does_not_prove_lost_points(self):
        moves = example()
        row = dict(moves=moves, key=identity(position(Game, moves)), task="defence",
                   results={"base": dict(status="miss", action=76)})
        result = adjudicate(row, 1024)
        self.assertIsNone(result["best"])
        self.assertEqual(result["results"][76]["outcome"], -1)

    def test_defence_map_enumerates_every_choice_and_preserves_unknown(self):
        moves = example()
        with TemporaryDirectory() as folder:
            src, out = Path(folder) / "in.jsonl", Path(folder) / "map.jsonl"
            src.write_text(json.dumps(dict(source="sample", game=0, moves=moves,
                                           late_used=[76, 62, 10])), encoding="utf-8")
            defence_map(src, out, jobs=2, budget=1024)
            answers = {r["action"]: r for r in map(json.loads, out.read_text().splitlines())}
            self.assertEqual(set(answers), set(position(Game, moves).get_available_actions()))
            self.assertEqual(answers[4]["outcome"], -1)
            self.assertIsNone(answers[62]["outcome"])
            self.assertIsNone(answers[62]["attempts"]["8"])

    def test_summarize_excludes_unknown_transitions(self):
        paired = [("miss", "ok"), ("ok", "miss"), ("ok", "unknown"), ("miss", "aborted")]
        cases = [dict(task="attack", results={"base": dict(status=a, nodes=11),
                                               "other": dict(status=b, nodes=19)}) for a, b in paired]
        change = summarize(cases)["attack"]["other"]
        self.assertEqual(change, dict(saved=1, new=1, ok=1, miss=1, unknown=1, aborted=1, nodes=19))


@unittest.skipUnless(hasattr(Game, "strategy_escape"), "requires test-strategy")
class EscapeTests(unittest.TestCase):
    def test_original_budget_and_cold_verification(self):
        g = position(Game, example())
        cap = 1_943_296
        ref = g.strategy_probe(0, cap, False, "base", False, True)
        self.assertEqual(ref[:2], ((76, -277, 15), cap))
        for late in (False, True):
            answer, spent, fallback = g.strategy_escape(cap, late)
            self.assertEqual(fallback, (76, 62, 10))
            self.assertEqual(answer[0], 62)
            self.assertLessEqual(answer[3], cap)
            self.assertGreater(spent, 0)
            self.assertLessEqual(spent, min(cap//5, 400000))
            for action, loses in [(76, True), (62, False)]:
                h = g.clone()
                self.assertTrue(h.do_action(action, True))
                self.assertEqual(h.can_force_win(9, 2_000_000)[0], loses)
        self.assertEqual(g.strategy_probe(0, cap, False, "base", False, True), ref)

    def test_trace_accounts_for_proof_budget(self):
        report = trace(example(), 0, 1_943_296, False, "escape", True)
        self.assertEqual(report["verified_fallback"], (76, 62, 10))
        self.assertGreater(report["proof_nodes"], 0)
        self.assertLessEqual(report["nodes"], report["budget"])

    def test_tiny_limits_and_full_width(self):
        g = position(Game, example())
        with self.assertRaises(ValueError):
            g.strategy_escape(0, False)
        for n in (1024, 4096):
            answer, used, activation = g.strategy_escape(n, True)
            self.assertIsNone(activation)
            self.assertEqual(used, 0)
            self.assertLessEqual(answer[3], n)
        ref = g.strategy_probe(4, 500000, True, "base", False)
        self.assertIsNotNone(ref[0])
        for policy in (*POLICIES, "escape", "late-escape"):
            self.assertEqual(ref, g.strategy_probe(4, 500000, True, policy, False))
            self.assertIn(g.strategy_timed(1, policy)[0], g.get_available_actions())

    def test_fixed_depth_checks_all_moves_from_the_same_side(self):
        row = prove(dict(moves=example(), key="sample"))
        self.assertEqual(row["task"], "defence")
        result = trial(row, 9, 500000, POLICIES)
        g = position(Game, example())
        self.assertEqual(set(result["results"]), set(POLICIES))
        for data in result["results"].values():
            self.assertLessEqual(data["nodes"], 500000)
            self.assertIn(data["action"], g.get_available_actions())
            self.assertEqual(data["status"] == "ok", check_move(g, "defence", data["action"], 0))
