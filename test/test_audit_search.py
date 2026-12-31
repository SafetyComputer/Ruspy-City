"""Regression checks for bounded certificates and stability counts."""
import json
from pathlib import Path
import unittest

from ruspy_city import Game
from arena.audit_search import audit, inspect, verify

if __package__:
    from .test_expert import ONLY_DEFENCE, after
else:
    from test_expert import ONLY_DEFENCE, after


class AuditTests(unittest.TestCase):
    def test_claim_needs_the_right_move_and_turn(self):
        game = Game(7, 7)
        for move in ONLY_DEFENCE:
            game = after(game, move)
        bad = next(m for m in game.get_available_actions() if m != 66)
        self.assertTrue(verify(game, 1, 66, 3, True, 100_000)[0])
        self.assertFalse(verify(game, 1, 66, 2, True, 100_000)[0])
        self.assertFalse(verify(game, 1, bad, 3, True, 100_000)[0])
        reply = after(game, 66)
        self.assertTrue(verify(reply, 0, None, 2, False, 100_000)[0])
        self.assertFalse(verify(reply, 0, None, 1, False, 100_000)[0])

    def test_nine_ply_opportunity_from_the_hard_set(self):
        path = Path(__file__).resolve().parents[1] / "arena" / "cases" / "v6-horizon.json"
        prefixes = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(prefixes), 480)
        prefix = prefixes[211]
        game = Game(7, 7)
        for move in prefix:
            game = after(game, move)
        self.assertFalse(game.can_force_win(8, 500_000)[0])
        self.assertTrue(game.can_force_win(9, 500_000)[0])
        player = len(prefix) % 2
        self.assertFalse(verify(game, player, 56, 9, True, 500_000)[0])
        self.assertTrue(verify(game, player, 57, 9, True, 500_000)[0])

    def test_summary_and_parallelism(self):
        args = ([ONLY_DEFENCE, []], {"current": Game}, [10_000, 20_000], 100_000)
        report = audit(*args, 1)
        self.assertEqual(report, audit(*args, 2))
        stats = report["counts"]["current"]
        self.assertEqual(stats["10000"], {"heuristic": 1, "confirmed": 1})
        self.assertIn("changed", stats["20000"])
        tactics = audit(*args, 1, win_in=3)["counts"]["current"]["10000"]
        self.assertEqual(tactics["kept"], 1)
        self.assertEqual(tactics["unavailable"], 1)
        for prefix in ([0], [True], [100]):
            with self.assertRaises(ValueError):
                inspect(prefix, {"current": Game}, [1024], 1024)
