from PySide6.QtCore import QThread, Signal


class MinimaxThread(QThread):

    searchComplete = Signal(int)

    def __init__(self, chessboard, parent=None, *, nodes=None):
        super().__init__(parent=parent)
        self.chessboard = chessboard
        self.nodes = nodes

    def run(self):
        chessboard = self.chessboard.inner.clone()
        if self.nodes is None:
            action = chessboard.minimax_best_move()
        else:
            action = chessboard.search_best_move(self.nodes)
        self.searchComplete.emit(action)
