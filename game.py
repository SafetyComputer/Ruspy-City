# coding:utf-8
import ctypes
import sys

from PySide6.QtCore import QEventLoop, QTimer, QSize, Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication
from qfluentwidgets import SplashScreen, FluentIcon, NavigationItemPosition, isDarkTheme, \
    MSFluentWindow

from app.common import MyFluentIcon, signalBus
from app.view import HomeInterface, PlayInterface, SettingInterface

import resources.resources


class Window(MSFluentWindow):

    def __init__(self, *, hidden=False):
        super().__init__()
        if hidden:
            self.setAttribute(Qt.WA_DontShowOnScreen)

        # create sub interface
        self.homeInterface = HomeInterface('Home', self)
        self.playInterface = PlayInterface('Play', self)
        self.settingInterface = SettingInterface('Setting', self)

        self.initNavigation()
        self.initWindow()
        self.connectSignalToSlot()

        self.splashScreen = SplashScreen(self.windowIcon(), self)
        self.splashScreen.setIconSize(QSize(102, 102))

        self.show()

        self.createSubInterface()
        self.splashScreen.finish()

    def initNavigation(self):
        self.addSubInterface(self.homeInterface, FluentIcon.HOME, 'Home')
        self.addSubInterface(self.playInterface, MyFluentIcon.GRID, 'Play')

        self.addSubInterface(self.settingInterface, FluentIcon.SETTING, 'Settings',
                             position=NavigationItemPosition.BOTTOM)

    def initWindow(self):

        self.resize(900, 700)
        self.setWindowIcon(QIcon(':/logo/icon.ico'))
        self.setWindowTitle('Ruspy City')

        desktop = QApplication.screens()[0].availableGeometry()
        w, h = desktop.width(), desktop.height()
        self.move(w // 2 - self.width() // 2, h // 2 - self.height() // 2)

    def createSubInterface(self):
        loop = QEventLoop(self)
        QTimer.singleShot(1500, loop.quit)
        loop.exec()

    def connectSignalToSlot(self):
        signalBus.micaEnableChanged.connect(self.setMicaEffectEnabled)

    def setMicaEffectEnabled(self, isEnabled: bool):
        """ set whether the mica effect is enabled, only available on Win11 """
        if sys.platform != 'win32' or sys.getwindowsversion().build < 22000:
            return

        self._isMicaEnabled = isEnabled

        if isEnabled:
            self.windowEffect.setMicaEffect(self.winId(), isDarkTheme())
        else:
            self.windowEffect.removeBackgroundEffect(self.winId())

        self.setBackgroundColor(self._normalBackgroundColor())


if __name__ == '__main__':
    if sys.platform == 'win32':
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("myappid")
    if len(sys.argv) == 3 and sys.argv[1] == "--smoke-test":
        from app.smoke import smoke_test
        sys.exit(smoke_test(Window, sys.argv[2]))
    app = QApplication(sys.argv)
    w = Window()
    sys.exit(app.exec())
