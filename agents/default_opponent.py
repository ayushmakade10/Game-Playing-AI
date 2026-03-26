import random


class DefaultOpponent:
    """
    Smart default opponent that satisfies the assignment requirement:
    - Plays a winning move if one exists.
    - Plays a blocking move if the opponent is about to win.
    - Otherwise plays randomly.

    Works with any game implementing BaseGame.
    """

    def __init__(self, player=-1):
        self.player = player        # which player value this agent represents
        self.opponent = -player     # the other player

    def select_action(self, game):
        valid_moves = game.get_valid_moves()
        if not valid_moves:
            return None

        # 1. Check for an immediate winning move
        for move in valid_moves:
            sim = game.clone()
            _, reward, done = sim.make_move(move)
            if done and sim.get_winner() == self.player:
                return move

        # 2. Check for a move that blocks the opponent's immediate win
        for move in valid_moves:
            sim = game.clone()
            # Temporarily check if opponent would win here
            sim.current_player = self.opponent
            sim.board = game.board.copy() if hasattr(game.board, 'copy') else game.board
            # Rebuild cleanly: clone game and simulate opponent playing
            sim2 = game.clone()
            sim2.current_player = self.opponent
            _, _, done = sim2.make_move(move)
            if done and sim2.get_winner() == self.opponent:
                return move

        # 3. Fall back to random
        return random.choice(valid_moves)