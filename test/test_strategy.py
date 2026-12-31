"""Small independent checks for the strategy research tools."""
from collections import Counter
import json
import random
import unittest

from ruspy_city import Game
from arena.endgames import _component, measure
from arena.position_dataset import HERE, extract, records
from arena.strategy_features import _center, describe
from arena.strategy_stats import delta, weights
from arena.strategy_match import check_openings
from arena.time_control import position
from arena.turning_points import points, replay_drop, trace


def chain(n):
    return [{v for v in (i-1, i+1) if 0 <= v < n} for i in range(n)]


class StrategyTests(unittest.TestCase):
    def test_tree_centroids_and_empty_pockets(self):
        self.assertEqual(_center(_component(chain(7), 0)), {3})
        self.assertEqual(_center(_component(chain(8), 7)), {3, 4})
        self.assertEqual(_center(_component(chain(5) + [set()], 3)), {2})
        self.assertEqual(_center(_component([{1, 3}, {0, 2}, {1, 3}, {0, 2}], 0)), set(range(4)))

    def test_geometry_and_safe_moves(self):
        game = Game(7, 7)
        self.assertEqual(describe(game)["static"], 84)
        rng = random.Random(72681)
        for _ in range(90):
            if game.game_over():
                game = Game(7, 7)
            before = game.get_state_planes()
            a, b = describe(game), measure(game)
            self.assertEqual(a["cells"], b["active_cells"])
            self.assertEqual(a["legal"], b["actions"])
            self.assertEqual(a["us_safe"], b["safe_actions"])
            self.assertEqual(a["us_squares"], b["safe_destinations"])
            self.assertEqual(a["wins"], b["wins"])
            if hasattr(game, "strategy_features"):
                self.assertEqual(game.strategy_features(),
                                 (a["static"], a["legal"]-a["us_safe"], a["opp_legal"]-a["them_safe"]))
            self.assertEqual(game.get_state_planes(), before)
            self.assertTrue(game.do_action(rng.choice(sorted(game.get_available_actions())), True))

    def test_replays_fold_and_pre_move_labels(self):
        path = HERE / "clock-results/hist-v6-v3.json"
        rows = list(records([("dev", path), ("clock", path)]))
        self.assertEqual(len(rows), 63)
        self.assertEqual({r["split"] for r in rows}, {"dev"})
        example = extract(rows[0])[0]
        self.assertEqual(example["moves"], rows[0]["moves"][:14])
        self.assertEqual(example["trace"], rows[0]["turns"][14-rows[0]["prefix"]])
        self.assertIsInstance(example["turn"], int)
        with self.assertRaises(ValueError):
            check_openings([example["moves"]], [example["moves"]])
        cases = list(points(json.loads(path.read_text(encoding="utf-8"))))
        self.assertEqual(Counter(x["reason"] for x in cases), {"fork": 31, "drop": 50})

    def test_clusters_and_board_weights(self):
        rows = [dict(cluster=k, key=k, y=1) for k in "aab"]
        self.assertEqual(weights(rows), [0.5, 0.5, 1])
        self.assertEqual(delta(rows, weights(rows), [0]*3, [1]*3)["ci95"], [1., 1.])


@unittest.skipUnless(hasattr(Game, "strategy_probe"), "run test-strategy for native probes")
class NativeStrategyTests(unittest.TestCase):
    def test_reference_unchanged_abort_and_full_width(self):
        moves = json.loads((HERE / "cases/v6-horizon.json").read_text())[0]
        g = position(Game, moves)
        for cap in (1024, 8000, 200000):
            ref = g.search_analysis(cap)
            log = trace(moves, 0, cap, False, "base")
            self.assertEqual((*log["result"], log["nodes"]), ref)
            self.assertTrue(log["events"])
            self.assertTrue(all(r["action"] in g.get_available_actions() for r in log["events"]))
        answer, nodes, events = g.strategy_probe(9, 1024, True, "base", True)
        self.assertIsNone(answer)
        self.assertEqual(nodes, 1024)
        self.assertTrue(all(x[3] == 0 for x in events))
        self.assertIsNone(events[-1][8])
        with self.assertRaises(ValueError):
            g.strategy_probe(0, 1024, True, "base", False)
        with self.assertRaises(ValueError):
            g.strategy_timed(12345, "risk")

    def test_aborted_recheck_with_independent_deadline_proof(self):
        data = json.loads((HERE / "clock-results/hist-v6-v3.json").read_text(encoding="utf-8"))
        row = list(points(data))[56]
        self.assertEqual((row["games"], len(row["moves"]), row["actions"]), ([44], 30, [76]))
        audit = replay_drop(data, row, 1_000_000)
        self.assertTrue(audit["reproduced"])
        warning, = audit["warnings"]
        self.assertEqual(warning["limit"], 10)
        self.assertTrue(warning["after"][0])
        self.assertFalse(warning["before"][0])
        g = position(Game, row["moves"])
        self.assertTrue(g.do_action(62, True))
        self.assertFalse(g.can_force_win(9, 1_000_000)[0])

    def test_matched_full_width_and_legal_policies(self):
        g = position(Game, [83, 7])
        ref = g.strategy_probe(3, 150000, True, "base", False)
        self.assertIsNotNone(ref[0])
        for policy in ("no-tail", "no-reduction", "pressure", "shield"):
            self.assertEqual(g.strategy_probe(3, 150000, True, policy, False), ref)
        for policy in ("base", "shield", "pressure"):
            self.assertIn(g.strategy_timed(1, policy)[0], g.get_available_actions())
        self.assertIn(g.strategy_probe(2, 150000, True, "risk", False)[0][0],
                      g.get_available_actions())
