"""Check the paired evidence and the shipped 7x7 inference path."""
import json
from pathlib import Path
import unittest

import ruspy_city
from ruspy_city import Game

from arena import selfplay
from arena.time_control import position


ROOT = Path(__file__).resolve().parents[1] / "arena" / "results"


def match(name):
    return json.loads((ROOT / "v7" / (name + ".json")).read_text(encoding="utf8"))


def key(moves):
    return selfplay.position_key(position(Game, moves))


class LearnedExpertTests(unittest.TestCase):
    def test_match_protocol_and_new_openings(self):
        previous = set()
        for version in ("v3", "v4", "v5", "v6"):
            for path in (ROOT / version).glob("*.json"):
                for row in json.loads(path.read_text(encoding="utf8"))["games"]:
                    previous.add(key(row["Moves"][:4]))

        for suite, opponents, count in (("clock", ["v3", "v6"], 64),
                                        ("150k", ["v3", "v6"], 48),
                                        ("repeat", ["v6"], 64)):
            reference = None
            for opponent in opponents:
                data = match(f"{opponent}-{suite}")
                settings = data["settings"]
                self.assertEqual(settings["baseline"], opponent)
                if suite == "150k":
                    self.assertEqual((settings["nodes"], settings["other_nodes"]), (150000, 150000))
                else:
                    self.assertEqual(settings["clock"], dict(step_ms=925, game_ms=18500, guard_ms=35))
                prefixes = [row["prefix"] for row in data["games"] if row["search_color"] == "Blue"]
                self.assertEqual(len(prefixes), count)
                if reference is not None:
                    self.assertEqual(prefixes, reference)
                else:
                    reference = prefixes
                    for prefix in prefixes:
                        first = key(prefix[:4])
                        self.assertNotIn(first, previous)
                        previous.add(first)

    @unittest.skipUnless(ruspy_city.ENGINE_VERSION == "expert-v7", "v7 release search only")
    def test_frozen_node_match_decisions(self):
        # The two colors are interleaved. Replay one decision per color with
        # its full prefix, including the rival's first move when necessary.
        for opponent in ("v3", "v6"):
            data = match(opponent + "-150k")
            for row in data["games"][:4]:
                ply = len(row["prefix"]) + int(row["search_color"] == "Green")
                g = position(Game, row["Moves"][:ply])
                self.assertEqual(g.search_best_move(data["settings"]["nodes"]), row["Moves"][ply])
