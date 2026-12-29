"""The desktop board caches native state once per move, never per paint."""
from ruspy_city import Game


class ChessBoard:
    action_to_pos = tuple(
        (row, col)
        for row in range(-3, 4)
        for col in range(-3, 4) if abs(row) + abs(col) <= 3
    )
    pos_to_action = {offset: i for i, offset in enumerate(action_to_pos)}

    def __init__(self, board_len=7):
        self.inner = Game(board_len, board_len)
        self._refresh()

    def _refresh(self):
        self.state = self.inner.get_state_planes()
        self.blue_turn = self.state[4][0][0]
        self.player_pos = self.inner.get_player_pos()
        self.active_pos = self.player_pos[0 if self.blue_turn else 1]
        self.available_actions = self.inner.get_available_actions()

    def clear_board(self):
        self.inner.clear_board()
        self._refresh()

    def do_action(self, action):
        if not self.inner.do_action(action, True):
            raise ValueError(f"Illegal action {action}")
        self._refresh()
