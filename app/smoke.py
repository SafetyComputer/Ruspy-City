"""Exercise the real packaged GUI and native extension in an isolated directory."""
import json
from pathlib import Path
import sys
import time
import traceback

from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication
from ruspy_city import ENGINE_VERSION, Game

from app.common.records import load_moves, save_moves


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def smoke_test(window_class, destination):
    output = Path(destination).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"frozen": bool(getattr(sys, "frozen", False)), "ok": False}
    app = QApplication([sys.argv[0]])
    errors = []
    sys.excepthook = lambda *args: errors.append("".join(traceback.format_exception(*args)))
    window = None

    def settle(seconds):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            app.processEvents()
            if errors:
                raise RuntimeError(errors[0])
            time.sleep(0.01)

    def capture(page, name):
        window.switchTo(page)
        settle(0.5)
        require(window.grab().save(str(output / (name + ".png"))), "Cannot capture " + name)

    try:
        window = window_class(hidden=True)
        report["platform"] = app.platformName()
        capture(window.homeInterface, "home")
        capture(window.settingInterface, "settings")
        play = window.playInterface
        require(play.autosave_folder is None, "Hidden window did not isolate player data")
        play.autosave_folder = output / "autosave"
        window.switchTo(play)
        settle(0.5)
        actions = play.expertMenu.menuActions()
        report["modes"] = [action.text() for action in actions]
        require(len(actions) == 4, "Expected both colors at both budgets")
        require(play.menu.view.count() == 2, "Unexpected modes")
        require(not hasattr(Game, "minimax_best_move"), "Unexpected old native engine")
        require(not ({"torch", "numpy", "torchvision", "matplotlib"} & sys.modules.keys()),
                "Unexpected desktop imports")

        # Use the actual menu actions, QThread and replay buttons.
        for index, label in ((0, "expert"), (3, "deep")):
            actions[index].trigger()
            widget = play.board_interface.currentWidget()
            if index == 0:
                settle(0.1)
                # Click the right edge of c6. Exercise the same handler as a player.
                x, y = widget.margin_size
                point = QPointF(x + 2.9 * widget.grid_size, y + 1.5 * widget.grid_size)
                for kind, buttons in ((QEvent.MouseButtonPress, Qt.LeftButton),
                                      (QEvent.MouseButtonRelease, Qt.NoButton)):
                    app.sendEvent(widget, QMouseEvent(kind, point, widget.mapToGlobal(point),
                                                      Qt.LeftButton, buttons, Qt.NoModifier))
                require(widget.history == [83], "Unexpected opening from mouse input")
            require(widget.searching, "No search in progress")
            deadline = time.monotonic() + 90
            while widget.searching and time.monotonic() < deadline:
                settle(0.03)
            require(not widget.searching, "Engine timed out")
            require(len(widget.history) == (2 if index == 0 else 1), "Missing Expert reply")
            path = save_moves(widget.history, output)
            require(load_moves(path) == widget.history, "Save mismatch")
            auto = widget.expert_record.path
            require(auto is not None and auto.parent == play.autosave_folder, "Missing autosave")
            require(load_moves(auto) == widget.history, "Autosave mismatch")
            saved = json.loads(auto.read_text(encoding="utf-8"))
            require(saved["AI Color"] == ("Green" if index == 0 else "Blue")
                    and saved["Mode"].lower() == label and saved["Nodes"] == widget.expert_nodes
                    and saved["Prefix Length"] == 0 and saved["Engine Version"] == ENGINE_VERSION,
                    "Incorrect autosave metadata")
            report["engine"] = saved["Engine Version"]
            report[label] = {"moves": widget.history, "nodes": widget.expert_nodes}
            state = widget.board.state
            settle(1.3)
            play.first_button.click()
            require(widget.current_step == 0, "First button failed")
            play.last_button.click()
            require(widget.board.state == state, "Replay mismatch")
            capture(play, label)

        play.tab_bar.tabItem(0).click()
        play.tab_bar.tabCloseRequested.emit(0)
        settle(0.1)
        require(play.step_card.scroll_area.grid.count() == 2, "Lost move list on tab close")
        play.previous_button.click()
        require(play.board_interface.currentWidget().current_step == 1, "Wrong tab for replay")
        report["ok"] = True
    except Exception:
        report["error"] = traceback.format_exc()
    finally:
        if window:
            stack = window.playInterface.board_interface
            for index in range(stack.count()):
                stack.widget(index).waitForSearch()
            window.close()
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["ok"] else 1
