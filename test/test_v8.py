"""Regression checks for the opt-in player and its paired comparisons."""
import json
from pathlib import Path
import unittest

import ruspy_city
from ruspy_city import Game

from arena.selfplay import position_key
from arena.time_control import position


ROOT = Path(__file__).resolve().parents[1] / "arena" / "results"


def read(name):
    return json.loads((ROOT / "v8" / (name + ".json")).read_text(encoding="utf8"))


def first_four(prefix):
    return position_key(position(Game, prefix[:4]))


class ChallengerTests(unittest.TestCase):
    def test_fresh_openings_and_paired_controls(self):
        used = set()
        for version in range(3, 8):
            for path in (ROOT / f"v{version}").glob("*.json"):
                for game in json.loads(path.read_text(encoding="utf8"))["games"]:
                    if len(game["prefix"]) >= 4:
                        used.add(first_four(game["prefix"]))
        for name, pairs in (("first-v7-clock", 96), ("v7-clock", 96),
                            ("v7-150k", 64), ("v7-repeat-150k", 64)):
            data = read(name)
            settings = data["settings"]
            self.assertEqual(settings["baseline"], "v7")
            if name.endswith("clock"):
                self.assertEqual(settings["clock"], dict(step_ms=925, game_ms=18500, guard_ms=35))
            else:
                self.assertEqual((settings["nodes"], settings["other_nodes"]), (150000, 150000))
            rows = data["games"]
            self.assertEqual(len(rows), 2 * pairs)
            for blue, green in zip(rows[::2], rows[1::2]):
                self.assertEqual((blue["search_color"], green["search_color"]), ("Blue", "Green"))
                self.assertEqual(blue["prefix"], green["prefix"])
                key = first_four(blue["prefix"])
                self.assertNotIn(key, used)
                used.add(key)
        for rival in ("v3", "v6"):
            control = read(rival + "-150k")
            self.assertEqual(control["settings"]["baseline"], rival)
            for field in ("nodes", "other_nodes", "candidate_sha256", "opening_sha256"):
                self.assertEqual(control["settings"][field], settings[field])
            self.assertEqual([g["prefix"] for g in control["games"]], [g["prefix"] for g in rows])

    def test_clock_replacements_keep_both_colors_and_all_starts(self):
        data = read("v7-clock")
        old = read("v7-clock-interrupted")
        first = data["settings"]["rerun_first_opening"]
        self.assertEqual(data["settings"]["sha256"], old["settings"]["sha256"])
        self.assertEqual(data["settings"]["clock"], old["settings"]["clock"])
        self.assertEqual(old["settings"]["openings"], list(range(first, 96)))
        def labels(records):
            return [(r["opening"], r["search_color"], r["prefix"]) for r in records]
        self.assertEqual(labels(data["games"][2 * first:]), labels(old["games"]))

    @unittest.skipUnless(ruspy_city.ENGINE_VERSION == "expert-v8", "v8 search only")
    def test_frozen_fixed_budget_decisions(self):
        for match in ("v7-150k", "v7-repeat-150k", "v3-150k", "v6-150k"):
            data = read(match)
            for row in data["games"][:4]:
                ply = len(row["prefix"]) + int(row["search_color"] == "Green")
                game = position(Game, row["Moves"][:ply])
                self.assertEqual(game.search_best_move(data["settings"]["nodes"]), row["Moves"][ply])
