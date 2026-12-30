from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QShortcut, QKeySequence
from PySide6.QtWidgets import QHBoxLayout, QStackedWidget, QVBoxLayout, QWidget
from qfluentwidgets import PushButton, FluentIcon, TabBar, InfoBar, RoundMenu, Action, \
    TransparentDropDownToolButton

from app.common import MyFluentIcon
from app.widgets import BoardWidget, StepCard


class PlayInterface(QWidget):
    def __init__(self, text, parent):
        super().__init__(parent)
        self.setMinimumSize(750, 500)
        self.setMouseTracking(True)
        self.setObjectName(text.replace(' ', '-'))

        self.tab_bar = TabBar(self)
        self.board_interface = QStackedWidget(self, objectName='boardInterface')
        # Hidden test windows must opt into an isolated output directory.
        self.autosave_folder = (None if self.window().testAttribute(Qt.WA_DontShowOnScreen)
                                else Path("games/autosave"))

        self._board_connections = []
        self.initWidgets()
        self.initShortcuts()
        self.initTab()

    def initWidgets(self):
        self.main_layout = QVBoxLayout()
        self.body_layout = QHBoxLayout()
        self.board_layout = QVBoxLayout()
        self.button_layout = QHBoxLayout()

        self.load_button = PushButton(self)
        self.load_button.setText("Import")
        self.load_button.setIcon(FluentIcon.DOWNLOAD)
        self.button_layout.addWidget(self.load_button)

        self.first_button = PushButton(self)
        self.first_button.setText('First')
        self.first_button.setIcon(MyFluentIcon.FIRST)
        self.button_layout.addWidget(self.first_button)

        self.previous_button = PushButton(self)
        self.previous_button.setText('Prev')
        self.previous_button.setIcon(MyFluentIcon.PREVIOUS)
        self.button_layout.addWidget(self.previous_button)

        self.next_button = PushButton(self)
        self.next_button.setText('Next')
        self.next_button.setIcon(MyFluentIcon.NEXT)
        self.button_layout.addWidget(self.next_button)

        self.last_button = PushButton(self)
        self.last_button.setText('Last')
        self.last_button.setIcon(MyFluentIcon.LAST)
        self.button_layout.addWidget(self.last_button)

        self.save_button = PushButton(self)
        self.save_button.setText("Save")
        self.save_button.setToolTip("Save a copy. Expert games also autosave in games/autosave.")
        self.save_button.setIcon(FluentIcon.SAVE)
        self.button_layout.addWidget(self.save_button)

        self.step_card = StepCard(self.onStepClicked)

        self.main_layout.addWidget(self.tab_bar)
        self.main_layout.addLayout(self.body_layout)

        self.body_layout.addLayout(self.board_layout)
        self.body_layout.addWidget(self.step_card)

        self.board_layout.addWidget(self.board_interface)
        self.board_layout.addLayout(self.button_layout)

        self.main_layout.setSpacing(0)
        self.main_layout.setContentsMargins(10, 5, 10, 10)
        self.body_layout.setSpacing(5)
        self.board_layout.setSpacing(5)

        self.setLayout(self.main_layout)

    def initTab(self):
        # add tab
        self.addTab(FluentIcon.PEOPLE, 'Game #0')

        self.tab_bar.setMovable(False)
        self.tab_bar.setTabMaximumWidth(200)
        self.tab_bar.setTabShadowEnabled(False)
        self.tab_bar.setTabSelectedBackgroundColor(QColor(255, 255, 255, 125), QColor(255, 255, 255, 50))
        self.tab_bar.itemLayout.setContentsMargins(0, 0, 0, 0)
        self.tab_bar.itemLayout.setSpacing(5)

        self.tab_bar.addButton.deleteLater()
        self.tab_bar.addButton = TransparentDropDownToolButton(FluentIcon.ADD, self)

        self.menu = RoundMenu(parent=self)
        self.menu.addAction(Action(FluentIcon.PEOPLE, 'Friend', triggered=self.onAddFriendTab, shortcut='Ctrl+N'))
        self.expertMenu = RoundMenu("Expert", self)
        self.expertMenu.setIcon(MyFluentIcon.CHIP)
        self.expertMenu.addActions([
            Action("Play as Blue (first)", triggered=lambda: self.onAddExpertTab()),
            Action("Play as Green (second)", triggered=lambda: self.onAddExpertTab(ai_first=True)),
            Action("Deep · Play as Blue", triggered=lambda: self.onAddExpertTab(deep=True)),
            Action("Deep · Play as Green", triggered=lambda: self.onAddExpertTab(deep=True, ai_first=True)),
        ])
        self.menu.addMenu(self.expertMenu)

        self.tab_bar.addButton.setMenu(self.menu)
        self.tab_bar.addButton.setIconSize(QSize(12, 12))
        self.tab_bar.widgetLayout.addWidget(self.tab_bar.addButton, 0, Qt.AlignLeft)

        self.tab_bar.currentChanged.connect(self.onTabChanged)
        self.tab_bar.tabCloseRequested.connect(self.onTabClosed)

    def connectButtons(self):
        # A background search can finish after switching tabs. Only the
        # selected board should update the common controls and move list.
        for signal, slot in self._board_connections:
            signal.disconnect(slot)

        board = self.board_interface.currentWidget()
        self._board_connections = [
            (self.load_button.clicked, board.onLoad),
            (self.first_button.clicked, board.onFirst),
            (self.previous_button.clicked, board.onPrevious),
            (self.next_button.clicked, board.onNext),
            (self.last_button.clicked, board.onLast),
            (self.save_button.clicked, board.onSave),
            (board.onNotFirstMove, self.first_button.setEnabled),
            (board.onNotFirstMove, self.previous_button.setEnabled),
            (board.onNotLastMove, self.next_button.setEnabled),
            (board.onNotLastMove, self.last_button.setEnabled),
            (board.onSaveAvailable, self.save_button.setEnabled),
            (board.onHistoryChanged, self.refreshSteps),
            (board.onStepChanged, self.refreshActiveStep),
        ]
        for signal, slot in self._board_connections:
            signal.connect(slot)
        board.refreshSignal()
        self.refreshSteps(board.history)
        self.refreshActiveStep(board.current_step)

    def initShortcuts(self):
        self.short_left = QShortcut(QKeySequence(Qt.Key_Left), self)
        self.short_right = QShortcut(QKeySequence(Qt.Key_Right), self)
        self.short_up = QShortcut(QKeySequence(Qt.Key_Up), self)
        self.short_down = QShortcut(QKeySequence(Qt.Key_Down), self)

        self.short_ctrl_n = QShortcut(QKeySequence(Qt.CTRL | Qt.Key_N), self)
        self.short_ctrl_o = QShortcut(QKeySequence(Qt.CTRL | Qt.Key_O), self)
        self.short_ctrl_s = QShortcut(QKeySequence(Qt.CTRL | Qt.Key_S), self)

        self.short_left.activated.connect(self.previous_button.click)
        self.short_right.activated.connect(self.next_button.click)
        self.short_up.activated.connect(self.first_button.click)
        self.short_down.activated.connect(self.last_button.click)
        self.short_ctrl_n.activated.connect(self.onAddFriendTab)
        self.short_ctrl_o.activated.connect(self.load_button.click)
        self.short_ctrl_s.activated.connect(self.save_button.click)

    def onStepClicked(self, index):
        self.board_interface.currentWidget().setCurrentStep(index + 1)

    def refreshSteps(self, history):
        self.step_card.addSteps(history)

    def refreshActiveStep(self, index):
        if index == 0:
            self.step_card.setAllInactive()
        else:
            self.step_card.setActiveStep(index - 1)

    def onAddFriendTab(self):
        self.addTab(FluentIcon.PEOPLE)

    def onAddExpertTab(self, *, deep=False, ai_first=False):
        if not hasattr(self.board_interface.currentWidget().board.inner, "search_best_move"):
            InfoBar.error(title="Expert requires a newer Rust engine",
                          content="Run python run_expert.py to build it.", parent=self)
            return
        self.addTab(MyFluentIcon.CHIP)
        widget = self.board_interface.currentWidget()
        widget.expert_nodes = 16_000_000 if deep else 4_000_000
        widget.expert_mode = "Deep" if deep else "Expert"
        widget.autosave_folder = self.autosave_folder
        if ai_first:
            widget.expertMove()

    def addTab(self, icon, text=""):
        if not text:
            text = f'Game #{max([int(tab.routeKey().split("#")[1]) for tab in self.tab_bar.items]) + 1}'
        self.tab_bar.addTab(text, text, icon)
        board = BoardWidget(text, self)
        self.board_interface.addWidget(board)
        self.board_interface.setCurrentWidget(board)
        self.tab_bar.setCurrentTab(text)
        self.connectButtons()

    def onTabChanged(self, index: int):
        self.board_interface.setCurrentIndex(index)
        self.connectButtons()

    def onTabClosed(self, index: int):
        if self.tab_bar.count() == 1:
            InfoBar.error(
                title="Error",
                content="You cannot close the last tab.",
                parent=self
            )
            return

        board = self.board_interface.widget(index)
        if board.searching:
            InfoBar.warning(title="Expert is thinking",
                            content="Wait for this move before closing the tab.", parent=self)
            return
        # TabBar emits currentChanged with the *new* index during removal.
        self.board_interface.removeWidget(board)
        self.tab_bar.removeTab(index)
        board.deleteLater()
