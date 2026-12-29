"""Exercise live checkpoints without writing to the player's games folder."""
from contextlib import chdir
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication, QWidget

from app.common.records import load_moves
from app.view import PlayInterface


SAMPLE = Path(__file__).resolve().parents[1] / "arena/results/Expert-Blue-vs-Minimax.abc"


class AutosaveTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.enterContext(chdir(folder))
        self.app = QApplication.instance() or QApplication([])
        self.window = QWidget()
        self.play = PlayInterface("Play", self.window)
        self.folder = Path("games/autosave")
        self.assertEqual(self.play.autosave_folder, self.folder)

    def tearDown(self):
        self.window.close()
        self.window.deleteLater()
        self.app.sendPostedEvents(None, QEvent.DeferredDelete)

    def test_full_game_replay_and_variation(self):
        friend = self.play.board_interface.currentWidget()
        self.assertTrue(friend.doAction(83))
        self.assertFalse(self.folder.exists())
        self.play.onAddExpertTab(deep=True)
        board = self.play.board_interface.currentWidget()
        moves = load_moves(SAMPLE)
        for index, move in enumerate(moves):
            self.assertTrue(board.doAction(move, by_expert=index % 2 == 1))
            self.assertEqual(load_moves(board.expert_record.path), moves[:index + 1])

        original, = self.folder.glob("*.abc")
        data = json.loads(original.read_text(encoding="utf-8"))
        self.assertEqual(data["Result"], "Blue Win")
        self.assertEqual(data["Score"], [42, 1])
        self.assertEqual(data["Mode"], "Deep")
        self.assertEqual(data["Nodes"], 16_000_000)
        self.assertEqual(data["AI Color"], "Green")
        self.assertEqual(data["Prefix Length"], 0)
        self.assertTrue(data["Engine Version"])
        board.onSave()
        manual, = Path("games").glob("*.abc")
        board.onFirst()
        board.onLast()
        self.assertEqual(json.loads(original.read_text(encoding="utf-8")), data)
        board.setCurrentStep(1)
        self.assertTrue(board.doAction(17))
        branch = board.expert_record.path
        self.assertNotEqual(branch, original)
        self.assertEqual(load_moves(branch), [83, 17])
        fork = json.loads(branch.read_text(encoding="utf-8"))
        self.assertEqual(fork["AI Color"], "Blue")
        self.assertEqual(fork["Prefix Length"], 1)
        self.assertEqual(fork["Result"], "Unfinished")
        self.assertEqual(load_moves(original), moves)
        self.assertEqual(load_moves(manual), moves)

        with patch("app.widgets.board_widget.QFileDialog.getOpenFileName",
                   return_value=(str(branch), "")):
            board.onLoad()
        board.onLast()
        self.assertIsNone(board.expert_record)
        self.assertEqual(len(list(self.folder.glob("*.abc"))), 2)
        self.assertTrue(board.doAction(board.board.available_actions[0]))
        self.assertEqual(board.expert_record.prefix, 2)
        self.assertEqual(load_moves(branch), [83, 17])

    def test_failed_commit_preserves_previous_move_and_retries(self):
        self.play.onAddExpertTab()
        board = self.play.board_interface.currentWidget()
        self.assertTrue(board.doAction(83, by_expert=True))
        path = board.expert_record.path
        self.assertFalse(board.doAction(-1))
        with (patch("app.common.records.QSaveFile") as writer,
              patch("app.widgets.board_widget.InfoBar.warning") as warning):
            writer.return_value.write.side_effect = len
            writer.return_value.commit.return_value = False
            self.assertTrue(board.doAction(17))
            self.assertTrue(board.expert_record.failed)
            self.assertEqual(load_moves(path), [83])
            warning.assert_called_once()
        self.assertTrue(board.doAction(board.board.available_actions[0], by_expert=True))
        self.assertFalse(board.expert_record.failed)
        self.assertEqual(load_moves(path), board.history)
        board.onRestart()
        self.assertIsNone(board.expert_record)
        self.assertTrue(board.doAction(83, by_expert=True))
        self.assertNotEqual(board.expert_record.path, path)
        self.assertEqual(len(load_moves(path)), 3)
