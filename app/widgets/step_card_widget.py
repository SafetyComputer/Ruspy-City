from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QGridLayout, QVBoxLayout, QSizePolicy, QWidget
from qfluentwidgets import CardWidget, CaptionLabel, isDarkTheme, SingleDirectionScrollArea, setFont

from app.common import convertMoveToNotation


class SingleStepCard(CardWidget):
    """ One move in a turn """

    def __init__(self, text, index, func, parent=None):
        self.index = index
        self.color = QColor(60, 144, 217) if index % 2 == 0 else QColor(26, 177, 100)
        self.active = False

        super().__init__(parent)

        self.label = CaptionLabel(text, self)
        setFont(self.label, 16)

        self.vBoxLayout = QVBoxLayout(self)
        self.vBoxLayout.setAlignment(Qt.AlignCenter)
        self.vBoxLayout.addWidget(self.label)

        self.setFixedSize(100, 35)

        self.clicked.connect(lambda: func(index))

    def setActive(self, active):
        self.active = active
        self._updateBackgroundColor()

    def _normalBackgroundColor(self):
        c = self.color.__copy__()
        if self.active:
            c.setAlpha(40 if isDarkTheme() else 80)
        else:
            c.setAlpha(13 if isDarkTheme() else 32)
        return c

    def _hoverBackgroundColor(self):
        c = self.color.__copy__()
        c.setAlpha(21 if isDarkTheme() else 16)
        return self.color

    def _pressedBackgroundColor(self):
        c = self.color.__copy__()
        c.setAlpha(21 if isDarkTheme() else 16)
        return self.color


class StepScrollArea(SingleDirectionScrollArea):
    def __init__(self):
        super().__init__()

        self.view = QWidget(self)
        self.view.setFixedWidth(230)
        self.setWidget(self.view)
        self.setWidgetResizable(True)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        self.setMinimumWidth(230)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self.setStyleSheet("QScrollArea {border: none; background:transparent}")
        self.view.setStyleSheet('QWidget {background:transparent}')

        self.grid = QGridLayout(self.view)
        self.grid.setContentsMargins(10, 10, 10, 10)
        self.grid.setSpacing(8)
        self.grid.setAlignment(Qt.AlignTop | Qt.AlignLeft)


class StepCard(CardWidget):
    def __init__(self, func):
        super().__init__()
        self.scroll_area = StepScrollArea()
        self.func = func

        self.vBoxLayout = QVBoxLayout(self)
        self.vBoxLayout.setAlignment(Qt.AlignCenter)
        self.vBoxLayout.addWidget(self.scroll_area)

    def addSteps(self, history):
        grid = self.scroll_area.grid
        while grid.count():
            card = grid.takeAt(0).widget()
            card.hide()
            card.deleteLater()

        for i, note in enumerate(convertMoveToNotation(history)):
            card = SingleStepCard(note, i, self.func)
            grid.addWidget(card, i // 2, i % 2)
            card.show()

        grid.activate()
        self.scroll_area.view.setMinimumHeight(grid.minimumSize().height())

    def setActiveStep(self, index):
        grid = self.scroll_area.grid
        for i in range(grid.count()):
            card = grid.itemAt(i).widget()
            card.setActive(i == index)
            if i == index:
                self.scroll_area.ensureWidgetVisible(card, 0, 8)

    def setAllInactive(self):
        self.setActiveStep(-1)
        self.scroll_area.verticalScrollBar().setValue(0)
