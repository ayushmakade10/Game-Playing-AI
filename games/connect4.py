import numpy as np
import copy
from games.base_game import BaseGame


class Connect4(BaseGame):
    """
    Standard 6x7 Connect 4.
    Board values: 1 = player 1, -1 = player 2, 0 = empty.
    Actions are column indices 0-6. Pieces fall to the lowest empty row.
    Board is stored as board[row][col], row 0 = top, row 5 = bottom.
    """

    ROWS = 6
    COLS = 7

    def __init__(self):
        self.board = None
        self.current_player = None
        self.done = None
        self.winner = None
        self.move_count = None
        self.reset()

    def reset(self):
        self.board = np.zeros((self.ROWS, self.COLS), dtype=np.int8)
        self.current_player = 1
        self.done = False
        self.winner = None
        self.move_count = 0
        return self.get_state()

    def get_valid_moves(self):
        if self.done:
            return []
        # A column is valid if its top cell is empty
        return [c for c in range(self.COLS) if self.board[0][c] == 0]

    def make_move(self, action):
        assert not self.done, "Game is already over."
        assert action in self.get_valid_moves(), f"Invalid move: column {action}"

        row = self._get_next_row(action)
        self.board[row][action] = self.current_player
        self.move_count += 1

        if self._check_win(self.current_player):
            self.done = True
            self.winner = self.current_player
            reward = 1
        elif self.move_count == self.ROWS * self.COLS:
            self.done = True
            self.winner = 0
            reward = 0
        else:
            reward = 0
            self.current_player *= -1

        return self.get_state(), reward, self.done

    def _get_next_row(self, col):
        """Find the lowest empty row in the given column."""
        for row in range(self.ROWS - 1, -1, -1):
            if self.board[row][col] == 0:
                return row
        raise ValueError(f"Column {col} is full.")

    def _check_win(self, player):
        b = self.board
        # Horizontal
        for r in range(self.ROWS):
            for c in range(self.COLS - 3):
                if all(b[r][c + i] == player for i in range(4)):
                    return True
        # Vertical
        for r in range(self.ROWS - 3):
            for c in range(self.COLS):
                if all(b[r + i][c] == player for i in range(4)):
                    return True
        # Diagonal (down-right)
        for r in range(self.ROWS - 3):
            for c in range(self.COLS - 3):
                if all(b[r + i][c + i] == player for i in range(4)):
                    return True
        # Diagonal (down-left)
        for r in range(self.ROWS - 3):
            for c in range(3, self.COLS):
                if all(b[r + i][c - i] == player for i in range(4)):
                    return True
        return False

    def is_terminal(self):
        return self.done

    def get_winner(self):
        return self.winner

    def get_state(self):
        # Flatten board from current player's perspective
        return self.board.flatten() * self.current_player

    def get_state_tuple(self):
        return tuple(self.board.flatten())

    def get_board(self):
        return self.board.copy()

    def render(self):
        symbols = {1: "X", -1: "O", 0: "."}
        print("  " + "   ".join(str(c) for c in range(self.COLS)))
        print("  " + "----" * self.COLS)
        for row in self.board:
            print("| " + " | ".join(symbols[v] for v in row) + " |")
        print("  " + "----" * self.COLS)
        print()

    def clone(self):
        return copy.deepcopy(self)