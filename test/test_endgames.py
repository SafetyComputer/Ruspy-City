"""Cross-check graph measurements against exhaustive two-ply native play."""
import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import Mock

from ruspy_city import Game


ARENA = Path(__file__).resolve().parents[1] / "arena"
ENDGAMES = runpy.run_path(str(ARENA / "endgames.py"))
measure = ENDGAMES["measure"]


def position(moves):
    game = Game(7, 7)
    for action in moves:
        if game.game_over() or not game.do_action(action, True):
            raise AssertionError("Invalid fixture")
    return game


def exhaustive(game, side):
    """Do not use any graph shortcuts, evaluation or search scores."""
    safe = []
    wins = draws = losses = losing_reply = 0
    for move in game.get_available_actions():
        child = game.clone()
        if not child.do_action(move, True):
            raise AssertionError("Illegal generated move")
        over, winner = child.is_game_over()
        if over:
            if winner == 1 - side:
                losses += 1
                continue
            wins += winner == side
            draws += winner is None
        else:
            for reply in child.get_available_actions():
                final = child.clone()
                if not final.do_action(reply, True):
                    raise AssertionError("Illegal generated reply")
                if final.is_game_over() == (True, 1 - side):
                    losing_reply += 1
                    break
            else:
                safe.append(move)
            continue
        safe.append(move)
    return dict(wins=wins, draws=draws, losses=losses, losing_reply=losing_reply,
                safe_actions=len(safe), safe_destinations=len({m // 4 for m in safe}),
                safe_stays=sum(m // 4 == 12 for m in safe))


def safe_pass(game, side):
    # The native game has no pass. Enumerate all opponent walls with fresh
    # flood fills rather than using any bridge or DFS interval information.
    graph = ENDGAMES["_graph"](game.get_state_planes())
    players = [r * 7 + c for r, c in game.get_player_pos()]

    def flood(start, blocked=None, limit=49):
        visited = {start}
        for _ in range(limit):
            more = {v for u in visited for v in graph[u] if v != blocked and v not in visited}
            if not more:
                break
            visited.update(more)
        return visited

    for dest in flood(players[1 - side], players[side], 3):
        for v in list(graph[dest]):
            graph[dest].remove(v)
            graph[v].remove(dest)
            theirs = flood(dest)
            if players[side] not in theirs and len(theirs) > len(flood(players[side])):
                return False
            graph[dest].add(v)
            graph[v].add(dest)
    return True


class EndgameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ARENA / "results/v3/holdout-150k.json"
        cls.records = json.loads(path.read_text(encoding="utf-8"))["games"]

    def test_start_and_terminal(self):
        start = measure(Game(7, 7))
        self.assertEqual((start["actions"], start["destinations"], start["walls"]), (32, 10, 20))
        self.assertEqual((start["active_edges"], start["cycle_rank"]), (84, 36))
        self.assertEqual((start["bridges"], start["articulations"]), (0, 0))
        self.assertEqual((start["safe_actions"], start["safe_stays"]), (32, 2))
        with self.assertRaises(ValueError):
            measure(position(self.records[0]["Moves"]))
        with self.assertRaises(ValueError):
            measure(Game(3, 3))

    def test_sampled_branches_match_native_rules(self):
        for index in (0, 1, 12, 38, 81, 112, 145):
            record = self.records[index]
            moves = record["Moves"]
            for ply in (len(record["prefix"]), len(moves) // 2, len(moves) - 2, len(moves) - 1):
                with self.subTest(index=index, ply=ply):
                    game = position(moves[:ply])
                    planes = game.get_state_planes()
                    actual = measure(game)
                    self.assertEqual(game.get_state_planes(), planes)
                    for key, value in exhaustive(game, ply % 2).items():
                        self.assertEqual(actual[key], value, key)
                    self.assertEqual(actual["pass_safe"], safe_pass(game, ply % 2))
                    self.assertLessEqual(actual["active_edges"], 84 - ply)

    def test_required_wall_gives_opponent_a_win(self):
        # A pass is hypothetical. Staying on the current square still costs a wall.
        moves = self.records[12]["Moves"][:35]
        profile = measure(position(moves))
        self.assertTrue(profile["pass_safe"])
        self.assertEqual(profile["stays"], 2)
        self.assertEqual(profile["actions"], 14)
        self.assertEqual(profile["losing_reply"], 14)
        self.assertEqual(profile["safe_actions"], 0)

    def test_tree_and_cycle(self):
        # A four-cycle with a 2-edge spur. The DFS root has one child but
        # is not a cut vertex. The final, disconnected square is ignored.
        graph = [{1, 3}, {0, 2}, {1, 3, 4}, {0, 2}, {2, 5}, {4}, set()]
        _, size, edges, cuts, bridges = ENDGAMES["_component"](graph, 0)
        self.assertEqual((size, edges, cuts, len(bridges)), (6, 6, 2, 2))

    def test_prefix_excluded_and_each_decision_counted_once(self):
        records = self.records[:2]
        path = Mock(spec=Path)
        path.read_text.return_value = json.dumps({"games": records})
        expected = sum(len(r["Moves"]) - len(r["prefix"]) for r in records)
        stats = ENDGAMES["analyze"]([path])
        self.assertEqual(stats["positions"], expected)
        for group in ("by_plies_played", "by_active_edges", "by_cycle_rank", "by_recorded_plies_left"):
            self.assertEqual(sum(row["positions"] for row in stats[group].values()), expected)
        self.assertEqual(stats["by_recorded_plies_left"]["1"]["positions"], len(records))
