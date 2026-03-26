import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque


# ---------------------------------------------------------------------------
# Neural network
# ---------------------------------------------------------------------------

class DQNNetwork(nn.Module):
    """
    Fully-connected network mapping board state → Q-values per action.

    Architecture:
      input (state_size) → 128 → 128 → output (n_actions)
    ReLU activations on hidden layers, no activation on output.
    """

    def __init__(self, state_size, n_actions, hidden_size=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_actions),
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# Replay buffer
# ---------------------------------------------------------------------------

class ReplayBuffer:
    """Fixed-size circular buffer storing (s, a, r, s', done) transitions."""

    def __init__(self, capacity=50_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


# ---------------------------------------------------------------------------
# DQN Agent
# ---------------------------------------------------------------------------

class DQNAgent:
    """
    Deep Q-Network agent with:
      - Experience replay (replay buffer)
      - Target network (frozen copy, synced every target_update steps)
      - ε-greedy exploration with decay
      - Invalid move masking

    Works with any game implementing BaseGame.
    """

    def __init__(
        self,
        player=1,
        state_size=9,       # 9 for TicTacToe, 42 for Connect4
        n_actions=9,        # 9 for TicTacToe, 7 for Connect4
        lr=1e-3,
        gamma=0.95,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        batch_size=64,
        buffer_capacity=50_000,
        target_update=200,  # sync target network every N steps
        hidden_size=128,
    ):
        self.player = player
        self.state_size = state_size
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Online network (trained every step)
        self.online_net = DQNNetwork(state_size, n_actions, hidden_size).to(self.device)
        # Target network (frozen, periodically synced)
        self.target_net = DQNNetwork(state_size, n_actions, hidden_size).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

        self.buffer = ReplayBuffer(buffer_capacity)
        self.steps_done = 0
        self.training = True

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_action(self, game):
        valid_moves = game.get_valid_moves()
        if not valid_moves:
            return None

        if self.training and random.random() < self.epsilon:
            return random.choice(valid_moves)

        state = game.get_state().astype(np.float32)
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        self.online_net.eval()
        with torch.no_grad():
            q_values = self.online_net(state_tensor).squeeze(0).cpu().numpy()
        self.online_net.train()

        # Mask invalid moves
        masked = np.full(self.n_actions, float('-inf'))
        for m in valid_moves:
            masked[m] = q_values[m]

        return int(np.argmax(masked))

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------

    def store_transition(self, state, action, reward, next_state, done):
        self.buffer.push(state, action, reward, next_state, done)

    def update(self):
        """Sample a mini-batch and perform one gradient update."""
        if len(self.buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        states_t      = torch.FloatTensor(states).to(self.device)
        actions_t     = torch.LongTensor(actions).to(self.device)
        rewards_t     = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t       = torch.FloatTensor(dones).to(self.device)

        # Current Q-values from online network
        current_q = self.online_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Target Q-values from target network
        with torch.no_grad():
            max_next_q = self.target_net(next_states_t).max(1)[0]
            target_q = rewards_t + (1 - dones_t) * self.gamma * max_next_q

        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.steps_done += 1

        # Sync target network periodically
        if self.steps_done % self.target_update == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return loss.item()

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(self, game, opponent, n_episodes=100_000, verbose_every=5000):
        """
        Train the DQN agent against an opponent for n_episodes games.
        Returns list of (episode, win_rate) tuples for plotting.
        """
        win_rates = []
        wins = draws = losses = 0
        total_loss = 0
        loss_steps = 0

        for ep in range(1, n_episodes + 1):
            state = game.reset().astype(np.float32)
            done = False

            while not done:
                if game.current_player == self.player:
                    action = self.select_action(game)
                    prev_state = game.get_state().astype(np.float32)
                    _, reward, done = game.make_move(action)
                    next_state = game.get_state().astype(np.float32)

                    # Reward from current player's perspective
                    if done:
                        winner = game.get_winner()
                        if winner == self.player:
                            adjusted_reward = 1.0
                        elif winner == 0:
                            adjusted_reward = 0.3   # small reward for draw
                        else:
                            adjusted_reward = -1.0
                    else:
                        adjusted_reward = 0.0

                    self.store_transition(prev_state, action, adjusted_reward, next_state, done)
                    loss = self.update()
                    if loss is not None:
                        total_loss += loss
                        loss_steps += 1
                else:
                    action = opponent.select_action(game)
                    if action is None:
                        break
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
                avg_loss = total_loss / loss_steps if loss_steps > 0 else 0
                win_rates.append((ep, win_rate))
                print(f"Episode {ep:>7} | Win: {win_rate:.2%} | "
                      f"Draw: {draws/total:.2%} | Loss: {losses/total:.2%} | "
                      f"ε={self.epsilon:.3f} | avg_loss={avg_loss:.4f}")
                wins = draws = losses = 0
                total_loss = 0
                loss_steps = 0

        return win_rates

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def save(self, path):
        torch.save({
            'online_net': self.online_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps_done': self.steps_done,
        }, path)
        print(f"DQN model saved to {path}")

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.online_net.load_state_dict(checkpoint['online_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.steps_done = checkpoint['steps_done']
        print(f"DQN model loaded from {path}")