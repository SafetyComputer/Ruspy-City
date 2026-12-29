from .chess_board import ChessBoard


def convertMoveToNotation(move_list, board_len=7):
    positions = [(0, 0), (board_len - 1, board_len - 1)]
    notation = []
    for i, action in enumerate(move_list):
        row, col = positions[i % 2]
        dr, dc = ChessBoard.action_to_pos[action // 4]
        row, col = row + dr, col + dc
        positions[i % 2] = row, col
        notation.append(f"{chr(ord('a') + col)}{board_len - row}{'ULDR'[action % 4]}")
    return notation
