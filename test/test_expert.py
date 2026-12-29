"""Rule-level tests for the deterministic engine and match openings."""
import json
from pathlib import Path
import runpy
import unittest

from ruspy_city import Game

ARENA = Path(__file__).resolve().parents[1] / "arena"
OPENINGS = runpy.run_path(str(ARENA / "search_match.py"))["OPENINGS"]


def after(game, action):
    child = game.clone()
    if not child.do_action(action, True):
        raise AssertionError(f"Illegal move {action}")
    return child


def wins_now(game, side):
    if game.game_over():
        return game.is_game_over()[1] == side
    return any(after(game, a).is_game_over() == (True, side)
               for a in game.get_available_actions())


class ExpertTests(unittest.TestCase):
    def test_only_defence_also_forces_a_win(self):
        game = Game(7, 7)
        moves = [88, 16, 62, 18, 44, 63, 49, 42, 74, 26, 45, 45, 73, 83, 59, 1,
                 65, 31, 83, 92, 55, 68, 30, 30, 6, 40, 76, 75, 66, 4, 43]
        for action in moves:
            self.assertFalse(game.game_over())
            self.assertTrue(game.do_action(action, True))
        legal = game.get_available_actions()
        self.assertEqual(len(legal), 37)
        # Verify the tactic without using any of the engine's evaluation.
        self.assertEqual([a for a in legal if not wins_now(after(game, a), 0)], [66])
        reply = after(game, 66)
        self.assertFalse(reply.game_over())
        self.assertEqual(len(reply.get_available_actions()), 22)
        for move in reply.get_available_actions():
            self.assertTrue(wins_now(after(reply, move), 1))
        self.assertEqual(game.search_best_move(1024), 66)
        self.assertEqual(game.search_analysis()[0:2], (66, 29997))

    def test_openings_and_repeatability(self):
        for opening in OPENINGS:
            game = Game(7, 7)
            for move in opening:
                game = after(game, move)
            planes = game.get_state_planes()
            answer = game.search_analysis(10_000)
            self.assertIn(answer[0], game.get_available_actions())
            self.assertEqual(answer, game.clone().search_analysis(10_000))
            self.assertEqual(planes, game.get_state_planes())

    def test_replay_match_records(self):
        for path in (ARENA / "results").glob("*.json"):
            match = json.loads(path.read_text(encoding="utf-8"))
            records = match["games"]
            pairs = set()
            for record in records:
                index, color = record["opening"], record["search_color"]
                with self.subTest(file=path.name, opening=index, color=color):
                    game = Game(7, 7)
                    moves = record["Moves"]
                    if match["settings"]["opponent"] != "prototype":
                        prefix = OPENINGS[index]
                        self.assertEqual(tuple(moves[:len(prefix)]), prefix)
                    self.assertNotIn((index, color), pairs)
                    pairs.add((index, color))
                    for action in moves:
                        self.assertFalse(game.game_over())
                        self.assertTrue(game.do_action(action, True))
                    self.assertTrue(game.game_over())
                    winner, score = game.game_result()
                    self.assertEqual(record["winner"], winner)
                    self.assertEqual(record["score"], list(score))
                    result = "D" if winner == "Draw" else "W" if winner == color else "L"
                    self.assertEqual(record["result"], result)
            self.assertEqual({i for i, c in pairs if c == "Blue"},
                             {i for i, c in pairs if c == "Green"})

    def test_reject_invalid_requests(self):
        with self.assertRaises(ValueError):
            Game(7, 7).search_best_move(0)
        with self.assertRaises(ValueError):
            Game(8, 8).search_best_move()
        game = Game(2, 2)
        while not game.game_over():
            game = after(game, game.search_best_move(1024))
        with self.assertRaises(ValueError):
            game.search_best_move()
