"""Run with python -m unittest discover -s test -p test_desktop_ai.py."""
import os
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from game import QApplication, Window
from alphazero import ChessBoard, TerritoryMCTS
from arena import MaxTerritory


class DesktopAITests(unittest.TestCase):
    def test_distances(self):
        planes = np.zeros((4, 3, 3), dtype=bool)
        player, opponent, horizontal, vertical = planes
        player[0, 0] = opponent[2, 2] = True
        horizontal[0, 0] = True
        d = ChessBoard.distance(*planes)
        self.assertEqual(d[1, 0], 3)
        self.assertEqual(d[2, 2], -1)
        vertical[0, 0] = True
        self.assertEqual(ChessBoard.distance(*planes)[0, 1], -1)

    def test_match(self):
        board = ChessBoard()
        robot = MaxTerritory(board)
        search = TerritoryMCTS(n_iters=50)
        while not board.is_game_over()[0]:
            self.assertLess(board.step_count, 84)
            action = robot.play() if board.step_count % 2 else search.get_action(board)
            self.assertIn(action, board.available_actions)
            board.do_action(action)
            self.assertEqual(board.copy().step_count, board.step_count)

    def test_reply_and_replay(self):
        app = QApplication.instance() or QApplication([])
        window = Window()
        play = window.playInterface
        for mode in ("Friend", "Max Territory", "Max Diff Sigmoid Territory",
                     "Max Percent Sigmoid Territory", "MCTS", "Minimax"):
            with self.subTest(mode=mode):
                if mode == "Friend":
                    play.onAddFriendTab()
                elif mode == "MCTS":
                    play.onAddMCTSTab()
                elif mode == "Minimax":
                    play.onAddMinimaxTab()
                else:
                    play.onAddRobotTab(mode)
                widget = play.board_interface.currentWidget()
                self.assertTrue(widget.doAction(widget.board.available_actions[-1]))
                if mode == "Friend":
                    self.assertTrue(widget.doAction(widget.board.available_actions[0]))
                elif mode == "MCTS":
                    widget.nnMove()
                elif mode == "Minimax":
                    widget.minimaxMove()
                else:
                    widget.robotMove()
                deadline = time.monotonic() + 60
                while len(widget.history) < 2 and time.monotonic() < deadline:
                    app.processEvents()
                    time.sleep(0.01)
                self.assertEqual(len(widget.history), 2)
                state = widget.board.state
                widget.onFirst()
                self.assertEqual(widget.current_step, 0)
                widget.onLast()
                np.testing.assert_array_equal(widget.board.state, state)
        window.hide()
