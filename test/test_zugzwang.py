"""Exercise the proof API on a real double zugzwang from the 7x7 corpus."""
import json
from pathlib import Path
import unittest

from ruspy_city import Game
from arena.check_endgames import move_outcome
from arena.zugzwang import compare_turns


DATA = Path(__file__).resolve().parents[1] / "arena" / "results" / "v3"


def position():
    data = json.loads((DATA / "calibrated-200k.json").read_text(encoding="utf-8"))
    game = Game(7, 7)
    for action in data["games"][75]["Moves"][:50]:
        assert game.do_action(action, True)
    return game


def survives(game, side, plies):
    """Can side avoid defeat for this many plies? Use only the public rules."""
    over, winner = game.is_game_over()
    if over or not plies:
        return not over or winner != 1 - side
    # The root player moves on even remaining counts in the four-ply test.
    check = any if plies % 2 == 0 else all

    def branches():
        for action in game.get_available_actions():
            child = game.clone()
            assert child.do_action(action, True)
            yield survives(child, side, plies - 1)
    return check(branches())


class EndgameProofTests(unittest.TestCase):
    def test_pass_converts_loss_to_win(self):
        game = position()
        original = game.get_state_planes()
        result = compare_turns(game, 100_000)
        self.assertEqual(result["status"], "pass_better")
        self.assertEqual(result["play"][1], -1)
        self.assertEqual(result["switched"][1], -1)
        self.assertIsNone(result["play"][3])
        self.assertEqual(len(game.get_available_actions()), 15)
        self.assertTrue(survives(game, 0, 2))
        self.assertFalse(survives(game, 0, 4))
        for switch in (False, True):
            action, value, nodes, plies = game.solve_endgame(100_000, switch, distance=True)
            self.assertEqual((value, plies), (-1, 4))
            self.assertLessEqual(nodes, 100_000)
            if not switch:
                self.assertIn(action, game.get_available_actions())
        self.assertEqual(move_outcome(game, result["play"][0], 0, 100_000), -1)
        self.assertEqual(game.search_analysis(100_000)[1], -29996)
        self.assertEqual(game.get_state_planes(), original)

    def test_unknown_never_becomes_a_draw(self):
        game = Game(7, 7)
        self.assertIsNone(game.solve_endgame(1024))
        self.assertEqual(compare_turns(game, 1024)["status"], "unknown")
        with self.assertRaises(ValueError):
            game.solve_endgame(1)
        game = position()
        while not game.game_over():
            self.assertTrue(game.do_action(game.get_available_actions()[0], True))
        with self.assertRaises(ValueError):
            game.solve_endgame(10_000)
