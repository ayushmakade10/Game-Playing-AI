import numpy as np
import random
import pickle
from collections import defaultdict


class QLearningAgent:
    """
    Tabular Q-learning agent.

    Q-table is a dict mapping state tuples to numpy arrays of Q-values,
    one per action. States never seen before are initialised to zeros.

    Suitable for Tic Tac Toe (~5k states).
    For Connect4, the table grows very large — use DQN instead.
    """

    def __init__(
        self,
        player=1,
        n_actions=9,
        alpha=0.1,       # learning rate
        gamma=0.95,      # discount factor
        epsilon=1.0,     # starting exploration rate
        epsilon_min=0.05,
        epsilon_decay=0.995,
    ):
        self.player = player
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q-table: state_tuple -> np.array of shape (n_actions,)
        self.q_table = defaultdict(lambda: np.zeros(self.n_actions))

        self.training = True    # set False to play greedily (no exploration)

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_action(self, game):
        valid_moves = game.get_valid_moves()
        if not valid_moves:
            return None

        if self.training and random.random() < self.epsilon:
            return random.choice(valid_moves)   # explore

        state = game.get_state_tuple()
        q_values = self.q_table[state].copy()

        # Mask invalid moves by setting their Q-values to -inf
        mask = np.full(self.n_actions, float('-inf'))
        for m in valid_moves:
            mask[m] = q_values[m]

        return int(np.argmax(mask))             # exploit

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------

    def update(self, state, action, reward, next_state, next_valid_moves, done):
        """Single Q-learning update step."""
        current_q = self.q_table[state][action]

        if done or not next_valid_moves:
            target = reward
        else:
            next_q = self.q_table[next_state]
            best_next = max(next_q[m] for m in next_valid_moves)
            target = reward + self.gamma * best_next

        self.q_table[state][action] += self.alpha * (target - current_q)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(self, game, opponent, n_episodes=50_000, verbose_every=5000):
        """
        Train the agent by playing against an opponent for n_episodes games.
        The opponent plays as the opposite player.

        Returns a list of win rates sampled every verbose_every episodes.
        """
        win_rates = []
        wins = draws = losses = 0

        for ep in range(1, n_episodes + 1):
            state = game.reset()
            state_tuple = game.get_state_tuple()
            done = False

            while not done:
                if game.current_player == self.player:
                    action = self.select_action(game)
                    prev_state_tuple = game.get_state_tuple()
                    _, reward, done = game.make_move(action)
                    next_state_tuple = game.get_state_tuple()
                    next_valid = game.get_valid_moves()

                    # Flip reward sign: from current player's perspective
                    adjusted_reward = reward if game.get_winner() == self.player else -reward if done else 0

                    self.update(
                        prev_state_tuple,
                        action,
                        adjusted_reward,
                        next_state_tuple,
                        next_valid,
                        done,
                    )
                else:
                    action = opponent.select_action(game)
                    _, _, done = game.make_move(action)

            winner = game.get_winner()
            if winner == self.player:
                wins += 1
            elif winner == 0:
                draws += 1
            else:
                losses += 1

            self.decay_epsilon()

            if ep % verbose_every == 0:
                total = wins + draws + losses
                win_rate = wins / total
                win_rates.append(win_rate)
                print(f"Episode {ep:>6} | Win: {win_rate:.2%} | "
                      f"Draw: {draws/total:.2%} | Loss: {losses/total:.2%} | "
                      f"ε={self.epsilon:.3f}")
                wins = draws = losses = 0

        return win_rates

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(dict(self.q_table), f)
        print(f"Q-table saved to {path} ({len(self.q_table)} states)")

    def load(self, path):
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.q_table = defaultdict(lambda: np.zeros(self.n_actions), data)
        print(f"Q-table loaded from {path} ({len(self.q_table)} states)")