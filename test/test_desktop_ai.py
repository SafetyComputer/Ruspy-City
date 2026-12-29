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
                     "Max Percent Sigmoid Territory", "MCTS", "Minimax", "Expert"):
            with self.subTest(mode=mode):
                if mode == "Friend":
                    play.onAddFriendTab()
                elif mode == "MCTS":
                    play.onAddMCTSTab()
                elif mode == "Minimax":
                    play.onAddMinimaxTab()
                elif mode == "Expert":
                    play.onAddExpertTab()
                else:
                    play.onAddRobotTab(mode)
                widget = play.board_interface.currentWidget()
                self.assertTrue(widget.doAction(widget.board.available_actions[-1]))
                if mode == "Friend":
                    self.assertTrue(widget.doAction(widget.board.available_actions[0]))
                elif mode == "MCTS":
                    widget.nnMove()
                elif mode in ("Minimax", "Expert"):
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
        play.onAddExpertTab(ai_first=True)
        widget = play.board_interface.currentWidget()
        expert_tab = play.tab_bar.currentTab()
        play.onAddFriendTab()
        other = play.board_interface.currentWidget()
        deadline = time.monotonic() + 60
        while not widget.history and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        self.assertEqual(len(widget.history), 1)
        self.assertFalse(widget.isMinimaxSearching)
        self.assertIs(play.board_interface.currentWidget(), other)
        self.assertEqual(play.step_card.scroll_area.grid.count(), 0)
        expert_tab.click()
        self.assertIs(play.board_interface.currentWidget(), widget)
        self.assertEqual(play.step_card.scroll_area.grid.count(), 1)
        play.short_left.activated.emit()
        self.assertEqual(widget.current_step, 0)
        play.last_button.click()
        self.assertEqual(widget.current_step, 1)
        window.hide()

    def test_turn_grid(self):
        from app.widgets.step_card_widget import StepCard
        app = QApplication.instance() or QApplication([])
        clicked = []
        panel = StepCard(clicked.append)
        panel.show()
        grid = panel.scroll_area.grid
        for width, count in ((250, 5), (360, 32), (250, 1), (250, 0)):
            panel.resize(width, 240)
            panel.addSteps(([83, 5] + [48] * 30)[:count])
            app.processEvents()
            self.assertEqual(grid.count(), count)
            for i in range(count):
                card = grid.itemAtPosition(i // 2, i % 2).widget()
                self.assertEqual(card.index, i)
                if i % 2:
                    left = grid.itemAt(i - 1).widget()
                    self.assertEqual(left.y(), card.y())
                    self.assertLess(left.x() + left.width(), card.x())
                elif i:
                    self.assertGreater(card.y(), grid.itemAt(i - 2).widget().y())
            if count:
                panel.setActiveStep(count - 1)
                card = grid.itemAt(count - 1).widget()
                self.assertTrue(card.active)
                if count == 32:
                    self.assertGreater(panel.scroll_area.verticalScrollBar().value(), 0)
                card.clicked.emit()
                self.assertEqual(clicked[-1], count - 1)
                panel.setAllInactive()
                self.assertFalse(card.active)
        panel.close()
