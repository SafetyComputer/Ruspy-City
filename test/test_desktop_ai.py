"""Desktop release tests. Run discovery with the current Rust wheel installed."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from game import QApplication, Window
from app.common import ChessBoard, convertMoveToNotation
from app.common.records import load_moves, save_moves
from ruspy_city import Game


class DesktopAITests(unittest.TestCase):
    def test_board_snapshot(self):
        board = ChessBoard()
        self.assertTrue(board.blue_turn)
        self.assertEqual(len(board.action_to_pos), 25)
        for move in board.available_actions:
            child = ChessBoard()
            child.do_action(move)
            self.assertFalse(child.blue_turn)
            self.assertEqual(child.player_pos[0], child.action_to_pos[move // 4])
            self.assertEqual(child.state, child.inner.get_state_planes())
            child.clear_board()
            self.assertEqual(child.state, board.state)
        self.assertEqual(convertMoveToNotation([83, 17]), ["c6R", "e2L"])
        self.assertFalse(board.inner.do_action(-1, True))
        self.assertFalse(board.inner.do_action(100, True))

    def test_no_legacy_engines(self):
        self.assertFalse(hasattr(Game, "minimax_best_move"))
        self.assertFalse(hasattr(Game, "play_against_minimax"))
        from app.config import cfg
        self.assertNotIn("MonteCarloTree", cfg.toDict())

    def test_save_and_validate(self):
        root = Path(__file__).resolve().parents[1]
        moves = load_moves(root / "arena/results/Expert-Blue-vs-Minimax.abc")
        with TemporaryDirectory() as folder:
            destination = Path(folder)
            first = save_moves(moves, destination)
            second = save_moves([83], destination)
            self.assertNotEqual(first, second)
            self.assertEqual(load_moves(first), moves)
            self.assertEqual(load_moves(second), [83])
            for invalid in ([True], [-1], [100], [83, 999], moves + [0]):
                with self.assertRaises(ValueError):
                    save_moves(invalid, destination)
            self.assertEqual(len(list(destination.iterdir())), 2)

    def test_reply_and_replay(self):
        app = QApplication.instance() or QApplication([])
        window = Window(hidden=True)
        self.addCleanup(window.close)
        play = window.playInterface
        self.assertEqual(play.menu.view.count(), 2)
        self.assertEqual(len(play.expertMenu.menuActions()), 4)
        self.assertFalse(hasattr(window.settingInterface, "MCTSGroup"))
        play.onAddFriendTab()
        widget = play.board_interface.currentWidget()
        for action in [83, 17]:
            self.assertTrue(widget.doAction(action))
        with TemporaryDirectory() as folder:
            bad = Path(folder) / "bad.abc"
            bad.write_text('{"Moves": [83, 999]}', encoding="utf-8")
            with patch("app.widgets.board_widget.QFileDialog.getOpenFileName",
                       return_value=(str(bad), "")):
                widget.onLoad()
            self.assertEqual(widget.history, [83, 17])

        play.expertMenu.menuActions()[0].trigger()
        widget = play.board_interface.currentWidget()
        self.assertEqual(widget.expert_nodes, 4_000_000)
        self.assertTrue(widget.doAction(83))
        widget.expertMove()
        self.assertTrue(widget.searching)
        widget.onFirst()
        self.assertEqual(widget.current_step, 1)
        deadline = time.monotonic() + 60
        while widget.searching and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        self.assertEqual(widget.history, [83, 17])
        state = widget.board.state
        widget.onFirst()
        self.assertEqual(widget.current_step, 0)
        widget.onLast()
        self.assertEqual(widget.board.state, state)

        play.expertMenu.menuActions()[2].trigger()
        self.assertEqual(play.board_interface.currentWidget().expert_nodes, 16_000_000)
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
        self.assertFalse(widget.searching)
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

    def test_close_first_tab_keeps_replay_connected(self):
        app = QApplication.instance() or QApplication([])
        window = Window(hidden=True)
        self.addCleanup(window.close)
        play = window.playInterface
        play.onAddFriendTab()
        remaining = play.board_interface.currentWidget()
        self.assertTrue(remaining.doAction(83))
        self.assertTrue(remaining.doAction(17))
        play.previous_button.click()
        play.tab_bar.tabItem(0).click()
        play.tab_bar.tabCloseRequested.emit(0)
        app.processEvents()
        self.assertIs(play.board_interface.currentWidget(), remaining)
        grid = play.step_card.scroll_area.grid
        self.assertEqual(grid.count(), 2)
        self.assertTrue(grid.itemAt(0).widget().active)
        play.last_button.click()
        self.assertEqual(remaining.current_step, 2)
        play.first_button.click()
        self.assertEqual(remaining.current_step, 0)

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
