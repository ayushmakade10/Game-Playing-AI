import time


class MinimaxAgent:
    """
    Minimax agent without alpha-beta pruning.

    For Tic Tac Toe: performs full game tree search.
    For Connect4: use depth-limited search (set max_depth).

    Tracks nodes visited for reporting purposes.
    """

    def __init__(self, player=1, max_depth=None):
        self.player = player
        self.max_depth = max_depth      # None = unlimited (full search)
        self.nodes_visited = 0

    def select_action(self, game):
        self.nodes_visited = 0
        valid_moves = game.get_valid_moves()
        if not valid_moves:
            return None

        best_score = float('-inf')
        best_action = valid_moves[0]

        for move in valid_moves:
            sim = game.clone()
            sim.make_move(move)
            score = self._minimax(sim, depth=1, is_maximising=False)
            if score > best_score:
                best_score = score
                best_action = move

        return best_action

    def _minimax(self, game, depth, is_maximising):
        self.nodes_visited += 1

        # Terminal state check
        if game.is_terminal():
            winner = game.get_winner()
            if winner == self.player:
                return 1
            elif winner == -self.player:
                return -1
            else:
                return 0

        # Depth limit reached — evaluate board heuristically
        if self.max_depth is not None and depth >= self.max_depth:
            return self._evaluate(game)

        valid_moves = game.get_valid_moves()

        if is_maximising:
            best = float('-inf')
            for move in valid_moves:
                sim = game.clone()
                sim.make_move(move)
                score = self._minimax(sim, depth + 1, False)
                best = max(best, score)
            return best
        else:
            best = float('inf')
            for move in valid_moves:
                sim = game.clone()
                sim.make_move(move)
                score = self._minimax(sim, depth + 1, True)
                best = min(best, score)
            return best

    def _evaluate(self, game):
        """
        Heuristic board evaluation for depth-limited search.
        Counts open sequences of 2 and 3 for each player.
        Used only when max_depth is set (Connect4 mode).
        """
        board = game.get_board()
        score = 0

        # Prefer centre column for Connect4
        if hasattr(board, 'shape') and board.ndim == 2:
            rows, cols = board.shape
            centre_col = cols // 2
            centre_array = board[:, centre_col]
            score += int(np.sum(centre_array == self.player)) * 3
            score -= int(np.sum(centre_array == -self.player)) * 3
            score += self._score_board(board, self.player)
            score -= self._score_board(board, -self.player)
        return score

    def _score_board(self, board, player):
        """Score all windows of 4 across the board for a given player."""
        score = 0
        rows, cols = board.shape

        def score_window(window, p):
            s = 0
            opp = -p
            if window.count(p) == 4:
                s += 100
            elif window.count(p) == 3 and window.count(0) == 1:
                s += 5
            elif window.count(p) == 2 and window.count(0) == 2:
                s += 2
            if window.count(opp) == 3 and window.count(0) == 1:
                s -= 4
            return s

        # Horizontal
        for r in range(rows):
            for c in range(cols - 3):
                window = list(board[r, c:c+4])
                score += score_window(window, player)
        # Vertical
        for r in range(rows - 3):
            for c in range(cols):
                window = list(board[r:r+4, c])
                score += score_window(window, player)
        # Diagonal down-right
        for r in range(rows - 3):
            for c in range(cols - 3):
                window = [board[r+i][c+i] for i in range(4)]
                score += score_window(window, player)
        # Diagonal down-left
        for r in range(rows - 3):
            for c in range(3, cols):
                window = [board[r+i][c-i] for i in range(4)]
                score += score_window(window, player)
        return score


import numpy as np  # noqa: E402 (needed by _evaluate)