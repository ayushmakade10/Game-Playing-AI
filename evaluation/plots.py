import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Bar chart: win/draw/loss rates for multiple agents
# ---------------------------------------------------------------------------

def plot_winrates(results_dict, title, filename):
    """
    results_dict: { agent_name: run_games_result_dict }
    Produces a grouped bar chart of win/draw/loss rates.
    """
    agents = list(results_dict.keys())
    wins   = [results_dict[a]['win_rate_p1'] for a in agents]
    draws  = [results_dict[a]['draw_rate']   for a in agents]
    losses = [results_dict[a]['win_rate_p2'] for a in agents]

    x = np.arange(len(agents))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, wins,   width, label='Win',  color='#1D9E75')
    ax.bar(x,         draws,  width, label='Draw', color='#888780')
    ax.bar(x + width, losses, width, label='Loss', color='#D85A30')

    ax.set_xticks(x)
    ax.set_xticklabels(agents, rotation=15, ha='right')
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.4)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


# ---------------------------------------------------------------------------
# Line chart: RL training curves
# ---------------------------------------------------------------------------

def plot_training_curve(win_rates, label, filename, title=None):
    """
    win_rates: list of (episode, win_rate) tuples or just list of win_rates.
    """
    fig, ax = plt.subplots(figsize=(9, 4))

    if win_rates and isinstance(win_rates[0], (list, tuple)):
        episodes = [x[0] for x in win_rates]
        rates    = [x[1] for x in win_rates]
    else:
        episodes = list(range(len(win_rates)))
        rates    = win_rates

    ax.plot(episodes, rates, linewidth=1.8, color='#534AB7', label=label)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Win rate")
    ax.set_ylim(0, 1)
    ax.set_title(title or f"Training curve — {label}")
    ax.axhline(0.5, color='gray', linestyle='--', linewidth=0.8, alpha=0.6, label='50% baseline')
    ax.legend()
    ax.grid(linestyle='--', alpha=0.3)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_multiple_training_curves(curves_dict, filename, title="Training curves"):
    """
    curves_dict: { label: [(episode, win_rate), ...] }
    """
    colors = ['#534AB7', '#1D9E75', '#D85A30', '#854F0B']
    fig, ax = plt.subplots(figsize=(10, 5))

    for (label, curve), color in zip(curves_dict.items(), colors):
        if curve and isinstance(curve[0], (list, tuple)):
            eps   = [x[0] for x in curve]
            rates = [x[1] for x in curve]
        else:
            eps   = list(range(len(curve)))
            rates = curve
        ax.plot(eps, rates, linewidth=1.8, color=color, label=label)

    ax.set_xlabel("Episode")
    ax.set_ylabel("Win rate")
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.axhline(0.5, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    ax.legend()
    ax.grid(linestyle='--', alpha=0.3)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


# ---------------------------------------------------------------------------
# Nodes visited comparison (Minimax vs Alpha-Beta)
# ---------------------------------------------------------------------------

def plot_nodes_comparison(data, filename, title="Nodes visited: Minimax vs Alpha-Beta"):
    """
    data: { label: avg_nodes_visited }
    """
    labels = list(data.keys())
    values = list(data.values())

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, values, color=['#534AB7', '#1D9E75'], width=0.4)
    ax.set_ylabel("Avg nodes visited per move")
    ax.set_title(title)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                f'{val:,.0f}', ha='center', va='bottom', fontsize=10)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


# ---------------------------------------------------------------------------
# Print a summary table to terminal
# ---------------------------------------------------------------------------

def print_results_table(results_dict, title="Results"):
    print(f"\n{'='*60}")
    print(f" {title}")
    print(f"{'='*60}")
    print(f"{'Agent':<25} {'Win%':>7} {'Draw%':>7} {'Loss%':>7} {'Avg moves':>10}")
    print(f"{'-'*60}")
    for name, r in results_dict.items():
        print(f"{name:<25} {r['win_rate_p1']:>7.1%} {r['draw_rate']:>7.1%} "
              f"{r['win_rate_p2']:>7.1%} {r['avg_game_length']:>10.1f}")
    print(f"{'='*60}\n")