import time


def run_games(game, agent1, agent2, n_games=1000, render=False):
    """
    Run n_games between agent1 (player 1) and agent2 (player -1).
    Both agents must implement select_action(game).

    Returns a dict with results and timing info.
    """
    wins = {1: 0, -1: 0, 0: 0}
    game_lengths = []
    nodes_data = []     # for Minimax agents
    start_time = time.time()

    for _ in range(n_games):
        game.reset()
        done = False
        move_count = 0

        while not done:
            current = game.current_player
            agent = agent1 if current == 1 else agent2
            action = agent.select_action(game)
            if action is None:
                break
            _, _, done = game.make_move(action)
            move_count += 1

            if render:
                game.render()

        winner = game.get_winner()
        wins[winner] = wins.get(winner, 0) + 1
        game_lengths.append(move_count)

        # Track nodes visited for Minimax agents
        for agent in [agent1, agent2]:
            if hasattr(agent, 'nodes_visited'):
                nodes_data.append(agent.nodes_visited)

    elapsed = time.time() - start_time

    return {
        'wins_p1':    wins.get(1, 0),
        'wins_p2':    wins.get(-1, 0),
        'draws':      wins.get(0, 0),
        'n_games':    n_games,
        'win_rate_p1': wins.get(1, 0) / n_games,
        'win_rate_p2': wins.get(-1, 0) / n_games,
        'draw_rate':   wins.get(0, 0) / n_games,
        'avg_game_length': sum(game_lengths) / len(game_lengths),
        'avg_nodes_visited': sum(nodes_data) / len(nodes_data) if nodes_data else None,
        'total_time_s': elapsed,
        'time_per_game_ms': (elapsed / n_games) * 1000,
    }


def run_timing_test(game, agent, duration_seconds=1800, label=""):
    """
    Run an agent for a fixed duration and count nodes visited.
    Used for the Connect4 Minimax timing requirement in the assignment.
    """
    import time

    max_moves = game.ROWS * game.COLS if hasattr(game, 'ROWS') else 9
    total_nodes = 0
    games_played = 0
    start = time.time()

    print(f"Running timing test for {duration_seconds}s — {label}")
    print(f"Max possible moves per game: {max_moves}")

    while time.time() - start < duration_seconds:
        game.reset()
        done = False
        while not done:
            action = agent.select_action(game)
            if action is None:
                break
            _, _, done = game.make_move(action)
            if hasattr(agent, 'nodes_visited'):
                total_nodes += agent.nodes_visited
        games_played += 1

        # Print progress every 60s
        elapsed = time.time() - start
        if games_played % 10 == 0:
            print(f"  {elapsed:.0f}s | Games: {games_played} | Nodes so far: {total_nodes:,}")

    elapsed = time.time() - start
    print(f"\n--- Timing test complete ({label}) ---")
    print(f"Duration:        {elapsed:.1f}s")
    print(f"Games played:    {games_played}")
    print(f"Total nodes:     {total_nodes:,}")
    print(f"Avg nodes/game:  {total_nodes // max(games_played, 1):,}")
    print(f"Max moves/game:  {max_moves}")
    return {
        'label': label,
        'duration_s': elapsed,
        'games_played': games_played,
        'total_nodes': total_nodes,
        'avg_nodes_per_game': total_nodes // max(games_played, 1),
    }