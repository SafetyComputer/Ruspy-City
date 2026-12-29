"""Exercise the actual standard streams used by a tournament runner."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

from ruspy_city import Game


ARENA = Path(__file__).resolve().parents[1] / "arena"
BOT = [sys.executable, "-B", str(ARENA / "bot.py")]


class BotTests(unittest.TestCase):
    def test_stateless_protocol_recovers_after_errors(self):
        path = ARENA / "results/Expert-Blue-vs-Minimax.abc"
        complete = json.loads(path.read_text(encoding="utf-8"))["Moves"]
        invalid = [None, 83, [True], [83.0], ["83"], [-1], [100], [0],
                   [83, 99], [83] * 85, complete, complete + [0]]
        bad = [b"", b"{", b"\xff", b"[]", b"{}"]
        bad.extend(json.dumps({"Moves": moves}).encode() for moves in invalid)
        first = b'{"Moves": [], "nodes": 4096}'
        requests = [first, *bad, b'{"Moves": [83]}', first]
        result = subprocess.run(BOT + ["--nodes", "1024"], check=True,
                                input=b"\n".join(requests) + b"\n",
                                capture_output=True, timeout=30)
        replies = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(replies), len(requests))
        self.assertEqual(replies[0], replies[-1])
        for error in replies[1:-2]:
            self.assertEqual(set(error), {"error"})
            self.assertTrue(error["error"])
        for moves, reply in [([], replies[0]), ([83], replies[-2])]:
            game = Game(7, 7)
            for move in moves:
                self.assertTrue(game.do_action(move, True))
            action, score, depth, nodes = game.search_analysis(1024)
            self.assertEqual(reply, dict(action=action, score=score, depth=depth, nodes=nodes))
            self.assertIn(action, game.get_available_actions())

    def test_reject_invalid_budget(self):
        result = subprocess.run(BOT + ["--nodes", "1023"], input=b"",
                                capture_output=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, b"")
