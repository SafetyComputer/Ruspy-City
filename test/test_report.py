"""Tests for per-opening statistics. The reporter needs no native module."""
import json
from pathlib import Path
import runpy
import unittest


ARENA = Path(__file__).resolve().parents[1] / "arena"
summarize = runpy.run_path(str(ARENA / "report.py"))["summarize"]


def pair(index, prefix, results):
    return [
        {"opening": index, "prefix": prefix, "search_color": color, "result": result,
         "Moves": prefix + [17, 32, 97]}
        for color, result in zip(("Blue", "Green"), results)
    ]


class ReportTests(unittest.TestCase):
    def test_paired_scoring_and_order_independence(self):
        games = pair(0, [], "WL") + pair(1, [83, 17], "WD") + pair(2, [80, 19], "LL")
        summary = summarize(games)
        self.assertEqual(summary, summarize(reversed(games)))
        self.assertEqual(summary["games"], 6)
        self.assertEqual(summary["pairs"], 3)
        self.assertEqual(summary["pair_wdl"], {"W": 1, "D": 1, "L": 1})
        self.assertEqual(summary["candidate"]["wdl"], {"W": 2, "D": 1, "L": 3})
        self.assertEqual(summary["baseline"]["wdl"], {"W": 3, "D": 1, "L": 2})
        self.assertEqual(summary["candidate"]["points"], 2.5)
        self.assertEqual(summary["baseline"]["points"], 3.5)
        self.assertEqual(summary["candidate"]["score_rate"], 2.5 / 6)
        self.assertEqual(summary["candidate"]["color_wdl"]["Blue"]["W"], 2)
        self.assertEqual(summary["baseline"]["color_wdl"]["Green"]["L"], 2)
        self.assertEqual(summary["candidate_score_ci95"], [0.0, 0.75])
        self.assertEqual(summary["paired_sign_p_two_sided"], 1.0)

    def test_pair_unit_and_ties(self):
        games = [g for i in range(6) for g in pair(i, [i], "WW")]
        summary = summarize(games)
        self.assertEqual(summary["paired_sign_p_two_sided"], 2 / 64)
        self.assertIsNone(summary["candidate_score_ci95"])
        games += pair(6, [6], "DD") + pair(7, [7], "WL")
        more = summarize(games)
        self.assertEqual(more["paired_sign_p_two_sided"], 2 / 64)
        self.assertEqual(more["pair_wdl"], {"W": 6, "D": 2, "L": 0})
        self.assertIsNone(summarize(pair(0, [], "WD"))["candidate_score_ci95"])

    def test_average_cost_uses_color_and_excludes_prefix(self):
        # Green makes two of the three searched moves after an odd prefix.
        blue, green = pair(0, [83], "DD")
        blue.update(nodes=[200, 400], seconds=[1, 2])
        green.update(nodes=[300, 700], seconds=[3, 5])
        summary = summarize([blue, green])
        self.assertEqual(summary["candidate"]["moves"], 3)
        self.assertEqual(summary["candidate"]["nodes_per_move"], 300)
        self.assertEqual(summary["candidate"]["seconds_per_move"], 2)
        self.assertEqual(summary["baseline"]["nodes_per_move"], 700 / 3)
        self.assertEqual(summary["baseline"]["seconds_per_move"], 5 / 3)
        green.pop("nodes")
        self.assertIsNone(summarize([blue, green])["candidate"]["nodes_per_move"])

    def test_reject_incomplete_duplicate_and_mismatched_openings(self):
        blue, green = pair(0, [], "DD")
        for games in ([], [blue], [blue, {}], [blue, blue], [blue, green, blue],
                      [blue, green] + pair(1, [], "LL"),
                      [blue, pair(0, [83], "DD")[1]],
                      [blue, dict(green, prefix=[83])],
                      [blue, dict(green, score=[22, 21])],
                      [blue, dict(green, winner="Green")],
                      [blue, dict(green, depths=[[1], [1]])],
                      [blue, dict(green, seconds=[1, float("nan")])]):
            with self.subTest(games=games), self.assertRaises(ValueError):
                summarize(games)
        with self.assertRaises(ValueError):
            summarize([blue, green], {"openings": [0, 1]})

    def test_budget_follows_engine_across_color_swap(self):
        settings = {"candidate_sha256": "a" * 64, "baseline_sha256": "b" * 64,
                    "nodes": 1024, "other_nodes": 4096, "openings": [0]}
        blue, green = pair(0, [], "DD")
        blue.update(nodes=[2048, 4096])
        green.update(nodes=[8192, 1024])
        report = summarize([blue, green], settings)
        self.assertEqual(report["candidate"]["nodes_per_move"], 1024)
        self.assertEqual(report["baseline"]["nodes_per_move"], 4096)
        green["nodes"][1] += 1
        with self.assertRaises(ValueError):
            summarize([blue, green], settings)

    def test_before_prefix_field(self):
        data = json.loads((ARENA / "results/short.json").read_text(encoding="utf-8"))
        report = summarize(data["games"])
        self.assertEqual(report["candidate"]["wdl"], {"W": 8, "D": 1, "L": 3})
        self.assertEqual(report["pair_wdl"], {"W": 3, "D": 2, "L": 1})
        self.assertIsNone(report["candidate"]["nodes_per_move"])
        self.assertEqual(report["candidate"]["moves"] + report["baseline"]["moves"], 469)
