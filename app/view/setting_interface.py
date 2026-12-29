# coding: utf-8

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget
from qfluentwidgets import (SettingCardGroup, SwitchSettingCard, OptionsSettingCard, RangeSettingCard, ColorSettingCard,
                            ScrollArea, ExpandLayout, Theme, InfoBar, setTheme, FluentIcon, TitleLabel)

from app.common import signalBus
from app.config import BoardBackgroundColorEnum, BoardGridColorEnum, cfg


class SettingInterface(ScrollArea):
    def __init__(self, text, parent=None):
        super().__init__(parent=parent)

        self.setObjectName(text.replace(' ', '-'))
        self.setMinimumSize(600, 500)

        self.scrollWidget = QWidget(self)

        self.expandLayout = ExpandLayout(self.scrollWidget)

        self.settingsLabel = TitleLabel('Settings', self.scrollWidget)
        self.settingsLabel.setFixedHeight(40)

        self.AppearanceGroup = SettingCardGroup("Appearance", self.scrollWidget)

        self.enableAcrylicCard = SwitchSettingCard(
            FluentIcon.TRANSPARENT,
            "Use Acrylic effect",
            "Acrylic effect has better visual experience, but it may cause the window to become stuck",
            configItem=cfg.enableAcrylicBackground,
            parent=self.AppearanceGroup
        )

        self.themeModeCard = OptionsSettingCard(
            cfg.themeMode,
            FluentIcon.CONSTRACT,
            "Application Theme",
            "Change the appearance of your application",
            texts=['Light', 'Dark', 'Use system setting'],
            parent=self.AppearanceGroup,
        )
        self.themeColorCard = ColorSettingCard(
            cfg.themeColor,
            FluentIcon.BRUSH,
            "Theme Color",
            "Change the theme color of your application",
            parent=self.AppearanceGroup,
        )
        self.boardBackgroundColorCard = OptionsSettingCard(
            cfg.boardBackground,
            FluentIcon.PALETTE,
            "Board Background Color",
            "Change the background of the board",
            texts=BoardBackgroundColorEnum.values(),
            parent=self.AppearanceGroup,
        )
        self.boardBackgroundAlphaCard = RangeSettingCard(
            cfg.boardBackgroundAlpha,
            FluentIcon.FIT_PAGE,
            "Board Background Opacity",
            "Change the opacity of the board background",
            parent=self.AppearanceGroup
        )
        self.boardGridColorCard = OptionsSettingCard(
            cfg.boardGridColor,
            FluentIcon.PALETTE,
            "Board Grid Color",
            "Change the grid color of the board",
            texts=BoardGridColorEnum.values(),
            parent=self.AppearanceGroup,
        )
        self.boardGridAlphaCard = RangeSettingCard(
            cfg.boardGridAlpha,
            FluentIcon.FIT_PAGE,
            "Board Grid Opacity",
            "Change the opacity of the board grid",
            parent=self.AppearanceGroup
        )
        self.showCoordinateCard = SwitchSettingCard(
            FluentIcon.FONT,
            "Show Coordinate",
            "Show the coordinate of the board",
            configItem=cfg.showCoordinate,
            parent=self.AppearanceGroup
        )

        self.AppearanceGroup.addSettingCard(self.themeModeCard)
        self.AppearanceGroup.addSettingCard(self.enableAcrylicCard)
        self.AppearanceGroup.addSettingCard(self.themeColorCard)
        self.AppearanceGroup.addSettingCard(self.boardBackgroundColorCard)
        self.AppearanceGroup.addSettingCard(self.boardBackgroundAlphaCard)
        self.AppearanceGroup.addSettingCard(self.boardGridColorCard)
        self.AppearanceGroup.addSettingCard(self.boardGridAlphaCard)
        self.AppearanceGroup.addSettingCard(self.showCoordinateCard)

        self.expandLayout.setSpacing(28)
        self.expandLayout.setContentsMargins(20, 10, 20, 20)

        self.expandLayout.addWidget(self.settingsLabel)
        self.expandLayout.addWidget(self.AppearanceGroup)

        self.resize(1200, 800)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setViewportMargins(0, 0, 0, 20)
        self.setWidget(self.scrollWidget)
        self.setWidgetResizable(True)

        self.__setQss()
        self.__connectSignalToSlot()

    def __connectSignalToSlot(self):
        """ connect signal to slot """
        cfg.appRestartSig.connect(self.__showRestartTooltip)
        cfg.themeChanged.connect(self.__onThemeChanged)

        self.enableAcrylicCard.checkedChanged.connect(signalBus.micaEnableChanged.emit)

    def __setQss(self):
        """ set style sheet """
        self.setStyleSheet("QScrollArea {border: none; background:transparent}")
        self.scrollWidget.setStyleSheet(
            "QWidget {background:transparent} QLabel#settingLabel { font: 33px 'Microsoft YaHei Light'}")

    def __showRestartTooltip(self):
        """ show restart tooltip """
        InfoBar.warning(
            '',
            'Configuration takes effect after restart',
            parent=self.window()
        )

    def __onThemeChanged(self, theme: Theme):
        """ theme changed slot """
        # change the theme of qfluentwidgets
        setTheme(theme)
