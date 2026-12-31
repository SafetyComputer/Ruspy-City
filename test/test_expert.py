"""Rule-level tests for the deterministic engine and match openings."""
import json
from pathlib import Path
import runpy
import unittest

from ruspy_city import Game
from arena.replay_clock import replay

ARENA = Path(__file__).resolve().parents[1] / "arena"
RUNNER = runpy.run_path(str(ARENA / "search_match.py"))
OPENINGS = RUNNER["OPENINGS"]

ONLY_DEFENCE = [88, 16, 62, 18, 44, 63, 49, 42, 74, 26, 45, 45, 73, 83, 59, 1,
                65, 31, 83, 92, 55, 68, 30, 30, 6, 40, 76, 75, 66, 4, 43]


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
        moves = ONLY_DEFENCE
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

    def test_review_marks_a_winning_reply(self):
        review = runpy.run_path(str(ARENA / "review_game.py"))["review"]
        prefix = ONLY_DEFENCE
        game = Game(7, 7)
        for move in prefix:
            game = after(game, move)
        mistake = next(a for a in game.get_available_actions()
                       if a != 66 and not after(game, a).game_over())
        position = after(game, mistake)
        moves = prefix + [mistake, position.search_best_move(1024)]
        rows = review(moves, 10_000)
        self.assertEqual(rows[-2]["winning_reply"], rows[-1]["played"])
        self.assertNotEqual(rows[-2]["suggested"], rows[-2]["played"])
        self.assertEqual(rows[-1]["score"], 29999)

    def test_seven_ply_finish(self):
        # Historical prototype match 103, before the last seven plies.
        # The engine proposes attacks, but the certificate is checked with
        # the game rules against EVERY defence. No score is trusted.
        match = json.loads((ARENA / "results/prototype.json").read_text(encoding="utf-8"))
        game = Game(7, 7)
        prefix = match["games"][103]["Moves"][:-7]
        for move in prefix:
            game = after(game, move)
        attacker = len(prefix) % 2
        self.assertEqual(game.search_analysis(30_000)[:2], (48, 29993))

        self.assertFalse(game.can_force_win(6, 100_000)[0])
        self.assertTrue(game.can_force_win(7, 100_000)[0])
        self.assertIsNone(game.can_force_win(9, 1024))

        def verify(position, remaining):
            if position.game_over():
                self.assertEqual(position.is_game_over()[1], attacker)
                return
            self.assertGreater(remaining, 0)
            if remaining % 2:
                attack = position.search_best_move(30_000 if remaining > 1 else 1024)
                verify(after(position, attack), remaining - 1)
            else:
                moves = position.get_available_actions()
                self.assertTrue(moves)
                for defence in moves:
                    verify(after(position, defence), remaining - 1)

        verify(game, 7)

    def test_win_draw_loss_at_the_same_decision(self):
        # One move before the 43rd ply of a frozen game. None of the
        # three choices below ends the game immediately.
        path = ARENA / "results/v5/v4-holdout-150k.json"
        moves = json.loads(path.read_text(encoding="utf-8"))["games"][69]["Moves"][:42]
        game = Game(7, 7)
        for move in moves:
            game = after(game, move)
        planes = game.get_state_planes()
        self.assertFalse(game.can_force_win(8, 200_000)[0])
        self.assertTrue(game.can_force_win(9, 200_000)[0])
        for move, expected in [(52, -1), (28, 0), (80, 1)]:
            child = after(game, move)
            self.assertEqual(-child.solve_endgame(500_000)[1], expected)
        self.assertEqual(game.search_analysis(200_000)[:2], (80, 29_991))
        self.assertEqual(game.get_state_planes(), planes)

    def test_bounded_search_contract(self):
        game = Game(7, 7)
        for plies, budget in [(0, 1024), (85, 1024), (5, 1023)]:
            with self.assertRaises(ValueError):
                game.can_force_win(plies, budget)
        for move in ONLY_DEFENCE:
            game = after(game, move)
        reply = after(game, 66)
        self.assertFalse(reply.can_force_win(1, opponent=True)[0])
        self.assertTrue(reply.can_force_win(2, opponent=True)[0])
        self.assertFalse(reply.can_force_win(2)[0])
        end = next(child for move in reply.get_available_actions()
                   if (child := after(reply, move)).game_over())
        with self.assertRaises(ValueError):
            end.can_force_win(1)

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
        for path in (ARENA / "results").rglob("*.json"):
            match = json.loads(path.read_text(encoding="utf-8"))
            if "clock" in match["settings"]:
                # Timed games carry their generated prefixes and per-turn
                # clock traces. Verify the actual deadlines and board results.
                with self.subTest(file=path.name):
                    summary = replay(match)
                    self.assertEqual(summary["pairs"], len(match["settings"]["openings"]))
                continue
            records = match["games"]
            pairs = set()
            for record in records:
                index, color = record["opening"], record["search_color"]
                with self.subTest(file=path.name, opening=index, color=color):
                    game = Game(7, 7)
                    moves = record["Moves"]
                    if match["settings"]["opponent"] != "prototype":
                        if "stage" in match["settings"]:
                            prefix = tuple(record["prefix"])
                        else:
                            prefix = RUNNER["opening"](index, match["settings"].get("seed"))
                        self.assertEqual(tuple(moves[:len(prefix)]), prefix)
                    if match["settings"]["opponent"] == "baseline":
                        self.assertEqual(sum(map(len, record["depths"])), len(moves) - len(prefix))
                        for side, visits in enumerate(record["nodes"]):
                            # An opening can allow a win before the other side moves.
                            searches = len(record["depths"][side])
                            first = len(prefix) + (side - len(prefix)) % 2
                            self.assertEqual(searches, len(moves[first::2]))
                            self.assertGreaterEqual(visits, searches)
                            key = "nodes" if side == int(color == "Green") else "other_nodes"
                            budget = match["settings"].get(key, match["settings"]["nodes"])
                            self.assertLessEqual(visits, searches * budget)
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
            if match["settings"]["opponent"] == "baseline":
                self.assertEqual({i for i, _ in pairs}, set(match["settings"]["openings"]))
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
