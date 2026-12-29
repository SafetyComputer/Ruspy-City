from PySide6.QtCore import QThread


class ExpertThread(QThread):
    """Search an immutable snapshot. The widget handles completion on the UI thread."""

    def __init__(self, game, nodes, parent):
        super().__init__(parent)
        self.game = game.clone()
        self.nodes = nodes
        self.action = None
        self.error = None

    def run(self):
        try:
            self.action = self.game.search_best_move(self.nodes)
        except Exception as error:
            self.error = str(error)
