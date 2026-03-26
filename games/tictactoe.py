import numpy as np
import copy
from games.base_game import BaseGame


class TicTacToe(BaseGame):
    """
    3x3 Tic Tac Toe.
    Board values: 1 = player 1 (X), -1 = player 2 (O), 0 = empty.
    Actions are integers 0-8 representing board cells (row-major order):
        0 | 1 | 2
        3 | 4 | 5
        6 | 7 | 8
    """

    def __init__(self):
        self.board = None
        self.current_player = None
        self.done = None
        self.winner = None
        self.reset()

    def reset(self):
        self.board = np.zeros(9, dtype=np.int8)
        self.current_player = 1   # player 1 always starts
        self.done = False
        self.winner = None
        return self.get_state()

    def get_valid_moves(self):
        if self.done:
            return []
        return [i for i in range(9) if self.board[i] == 0]

    def make_move(self, action):
        assert not self.done, "Game is already over."
        assert action in self.get_valid_moves(), f"Invalid move: {action}"

        self.board[action] = self.current_player

        if self._check_win(self.current_player):
            self.done = True
            self.winner = self.current_player
            reward = 1
        elif len(self.get_valid_moves()) == 0:
            self.done = True
            self.winner = 0
            reward = 0
        else:
            reward = 0
            self.current_player *= -1  # switch player

        return self.get_state(), reward, self.done

    def _check_win(self, player):
        b = self.board
        wins = [
            (0, 1, 2), (3, 4, 5), (6, 7, 8),  # rows
            (0, 3, 6), (1, 4, 7), (2, 5, 8),  # cols
            (0, 4, 8), (2, 4, 6),              # diagonals
        ]
        return any(b[a] == b[b_] == b[c] == player for a, b_, c in wins)

    def is_terminal(self):
        return self.done

    def get_winner(self):
        return self.winner

    def get_state(self):
        # State from current player's perspective: their pieces = 1, opponent = -1
        return self.board * self.current_player

    def get_state_tuple(self):
        return tuple(self.board)

    def get_board(self):
        return self.board.copy()

    def render(self):
        symbols = {1: "X", -1: "O", 0: "."}
        b = self.board
        print(f" {symbols[b[0]]} | {symbols[b[1]]} | {symbols[b[2]]}")
        print("---+---+---")
        print(f" {symbols[b[3]]} | {symbols[b[4]]} | {symbols[b[5]]}")
        print("---+---+---")
        print(f" {symbols[b[6]]} | {symbols[b[7]]} | {symbols[b[8]]}")
        print()

    def clone(self):
        return copy.deepcopy(self)