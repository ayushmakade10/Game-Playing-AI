import numpy as np


class MinimaxAlphaBetaAgent:
    """
    Minimax agent WITH alpha-beta pruning.

    Produces identical decisions to MinimaxAgent but visits
    significantly fewer nodes. Tracks nodes_visited for comparison.

    For Connect4: set max_depth (recommended: 5).
    """

    def __init__(self, player=1, max_depth=None):
        self.player = player
        self.max_depth = max_depth
        self.nodes_visited = 0

    def select_action(self, game):
        self.nodes_visited = 0
        valid_moves = game.get_valid_moves()
        if not valid_moves:
            return None

        best_score = float('-inf')
        best_action = valid_moves[0]
        alpha = float('-inf')
        beta = float('inf')

        for move in valid_moves:
            sim = game.clone()
            sim.make_move(move)
            score = self._alphabeta(sim, depth=1, alpha=alpha, beta=beta, is_maximising=False)
            if score > best_score:
                best_score = score
                best_action = move
            alpha = max(alpha, best_score)

        return best_action

    def _alphabeta(self, game, depth, alpha, beta, is_maximising):
        self.nodes_visited += 1

        if game.is_terminal():
            winner = game.get_winner()
            if winner == self.player:
                return 1
            elif winner == -self.player:
                return -1
            else:
                return 0

        if self.max_depth is not None and depth >= self.max_depth:
            return self._evaluate(game)

        valid_moves = game.get_valid_moves()

        if is_maximising:
            value = float('-inf')
            for move in valid_moves:
                sim = game.clone()
                sim.make_move(move)
                value = max(value, self._alphabeta(sim, depth + 1, alpha, beta, False))
                alpha = max(alpha, value)
                if alpha >= beta:
                    break   # beta cut-off
            return value
        else:
            value = float('inf')
            for move in valid_moves:
                sim = game.clone()
                sim.make_move(move)
                value = min(value, self._alphabeta(sim, depth + 1, alpha, beta, True))
                beta = min(beta, value)
                if alpha >= beta:
                    break   # alpha cut-off
            return value

    def _evaluate(self, game):
        board = game.get_board()
        score = 0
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

        for r in range(rows):
            for c in range(cols - 3):
                score += score_window(list(board[r, c:c+4]), player)
        for r in range(rows - 3):
            for c in range(cols):
                score += score_window(list(board[r:r+4, c]), player)
        for r in range(rows - 3):
            for c in range(cols - 3):
                score += score_window([board[r+i][c+i] for i in range(4)], player)
        for r in range(rows - 3):
            for c in range(3, cols):
                score += score_window([board[r+i][c-i] for i in range(4)], player)
        return score