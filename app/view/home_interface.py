import ruspy_city

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import (
    BodyLabel, FluentIcon, HeaderCardWidget, HyperlinkButton, ImageLabel,
    SimpleCardWidget, SingleDirectionScrollArea, TitleLabel,
)


class HomeInterface(SingleDirectionScrollArea):
    def __init__(self, text, parent):
        super().__init__(parent)
        self.setObjectName(text)
        self.view = QWidget(self)
        self.setWidget(self.view)
        self.setWidgetResizable(True)
        self.setStyleSheet("QScrollArea {border: none; background: transparent}")
        self.view.setStyleSheet("QWidget {background: transparent}")
        layout = QVBoxLayout(self.view)
        layout.setContentsMargins(20, 20, 20, 24)
        layout.setSpacing(12)

        header = SimpleCardWidget(self.view)
        row = QHBoxLayout(header)
        row.setContentsMargins(24, 20, 24, 20)
        row.setSpacing(20)
        icon = ImageLabel(":/logo/icon.png", header)
        icon.scaledToWidth(88)
        row.addWidget(icon)
        intro = QVBoxLayout()
        title = "Ruspy City"
        version = getattr(ruspy_city, "ENGINE_VERSION", "")
        if version.startswith("expert-v"):
            title += "  ·  Expert " + version.removeprefix("expert-")
        intro.addWidget(TitleLabel(title, header))
        intro.addWidget(BodyLabel("Move, build walls and claim the larger territory.", header))
        row.addLayout(intro, 1)
        row.addWidget(HyperlinkButton("https://github.com/SafetyComputer/Ruspy-City",
                                      "GitHub", header, FluentIcon.GITHUB))
        layout.addWidget(header)

        for title, description in [
            ("Start a game",
             "Go to <b>Play</b> and select <b>+</b>. Choose <b>Friend</b> for a local game or "
             "<b>Expert</b> to play the computer. Blue starts at the top left and moves first. "
             "Green starts at the bottom right."),
            ("Move and build",
             "Move up to three squares horizontally or vertically. You can turn or stay put. "
             "You cannot cross a wall or pass through the other player. Click near an open "
             "edge of the destination square to place a wall there and finish your turn."),
            ("Scoring",
             "The game ends when walls separate the players. Each player scores one point "
             "for every square they can still reach. Empty regions count for neither side. "
             "The higher score wins."),
            ("Expert and Deep",
             "Both use the same deterministic search. Expert considers up to four million "
             "nodes per turn. Deep searches up to sixteen million and takes longer. "
             "Each move is saved in <b>games/autosave</b>. Use <b>Import</b> to replay "
             "a game. Playing a different move after rewinding starts a new file."),
        ]:
            card = HeaderCardWidget(self.view)
            card.setTitle(title)
            label = BodyLabel(description, card)
            label.setWordWrap(True)
            card.viewLayout.addWidget(label)
            layout.addWidget(card)

        layout.addWidget(HyperlinkButton("https://github.com/Kewei-cpu/Alpha-Besieged-City",
                                         "Original project by Keweijun", self.view),
                         0, Qt.AlignLeft)
        layout.addStretch()
