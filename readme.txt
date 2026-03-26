CS7IS2 Assignment 3 — README
=============================

REQUIREMENTS
------------
Python 3.9+
Install dependencies:
  pip install numpy torch matplotlib


PROJECT STRUCTURE
-----------------
project/
  games/
    base_game.py          Shared game interface (abstract base class)
    tictactoe.py          Tic Tac Toe engine (3x3)
    connect4.py           Connect 4 engine (6x7)
  agents/
    default_opponent.py   Smart default opponent (win > block > random)
    minimax.py            Minimax without alpha-beta pruning
    minimax_ab.py         Minimax with alpha-beta pruning
    q_learning.py         Tabular Q-learning agent
    dqn.py                Deep Q-Network agent (PyTorch)
  evaluation/
    runner.py             run_games() and run_timing_test()
    plots.py              All chart generation (matplotlib)
  models/                 Saved RL model weights (auto-created)
  results/                Output graphs and CSVs (auto-created)
  main.py                 CLI entry point
  readme.txt              This file


COMMAND LINES
-------------

1. TRAIN Q-LEARNING
-------------------
# Tic Tac Toe (vs smart default opponent)
python main.py --mode train --game ttt --agent qlearning --episodes 50000

# Connect 4 (vs random opponent, as per assignment spec)
python main.py --mode train --game c4 --agent qlearning --episodes 200000


2. TRAIN DQN
------------
# Tic Tac Toe
python main.py --mode train --game ttt --agent dqn --episodes 50000

# Connect 4
python main.py --mode train --game c4 --agent dqn --episodes 300000


3. EVALUATE ALL AGENTS
----------------------
# Tic Tac Toe — runs all agents vs default opponent + head-to-head
python main.py --mode eval --game ttt --n_games 1000

# Connect 4
python main.py --mode eval --game c4 --n_games 1000


4. MINIMAX TIMING TEST (assignment requirement)
-----------------------------------------------
# Connect 4 — runs 30-minute timing test comparing Minimax vs Alpha-Beta
# (use --game c4 only; reports nodes visited)
python main.py --mode timing --game c4

# Tic Tac Toe timing test (completes instantly — full search is feasible)
python main.py --mode timing --game ttt


5. PLAY INTERACTIVELY
---------------------
# Play against Minimax+AB on Tic Tac Toe (default)
python main.py --mode play --game ttt --agent minimax_ab

# Play against DQN on Connect 4
python main.py --mode play --game c4 --agent dqn

# Play against Q-Learning on Tic Tac Toe
python main.py --mode play --game ttt --agent qlearning


NOTES
-----
- RL models are saved to models/ after training and auto-loaded during eval/play.
- All graphs are saved to results/ as PNG files.
- For the assignment timing test requirement, run mode=timing on c4.
  The test runs for 30 minutes each for Minimax and Minimax+AB, then
  outputs nodes visited and saves a comparison chart.
- Connect4 Minimax uses depth-limited search (depth=5) with a heuristic
  evaluation function (centre preference + open line scoring). Full search
  is computationally infeasible; depth=5 is justified in the report.
- Connect4 RL training uses a fully random opponent as specified in the
  assignment brief ("use completely random opponent" for Connect4 RL).