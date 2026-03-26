import numpy as np
from abc import ABC, abstractmethod


class BaseGame(ABC):
    """
    Abstract base class for all games.
    Every agent is written against this interface so it works
    with both TicTacToe and Connect4 without modification.
    """

    @abstractmethod
    def reset(self):
        """Reset the board to the initial state. Returns the initial state."""
        pass

    @abstractmethod
    def get_valid_moves(self):
        """Return a list of valid actions from the current state."""
        pass

    @abstractmethod
    def make_move(self, action):
        """
        Apply action to the current state.
        Returns (next_state, reward, done)
          reward: +1 current player wins, -1 loses, 0 otherwise
          done: True if game is over
        """
        pass

    @abstractmethod
    def is_terminal(self):
        """Return True if the game is over."""
        pass

    @abstractmethod
    def get_winner(self):
        """Return 1 if player 1 won, -1 if player 2 won, 0 for draw, None if ongoing."""
        pass

    @abstractmethod
    def get_state(self):
        """
        Return the board as a numpy array suitable for RL agents.
        Values: 1 = current player, -1 = opponent, 0 = empty.
        Always from the perspective of the player whose turn it is.
        """
        pass

    @abstractmethod
    def get_state_tuple(self):
        """Return a hashable tuple of the board state for use as a Q-table key."""
        pass

    @abstractmethod
    def render(self):
        """Print the board to the terminal."""
        pass

    @abstractmethod
    def clone(self):
        """Return a deep copy of the game for use in tree search."""
        pass