"""Turns the tournament CSV files into PNG charts.

Usage: python3 python/plot_results.py [results_dir]

Reads <results_dir>/matchup_summary.csv (and, if present, the block-size
sweep under <results_dir>/block_sweep) and writes:
  outcome_heatmaps.png  X win % / draw % / O win % for every pairing
  gpu_speedup.png       GPU-vs-CPU speed-up per pairing (GPU runs only)
  block_size_sweep.png  minimax-vs-minimax throughput per CUDA block size
"""

import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PLAYERS = ["random", "heuristic_a", "heuristic_b", "minimax"]


def read_rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def plot_heatmaps(rows, out_path):
    metrics = [("x_win_pct", "X (first player) wins %"),
               ("draw_pct", "Draws %"),
               ("o_win_pct", "O (second player) wins %")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (key, title) in zip(axes, metrics):
        grid = [[float("nan")] * len(PLAYERS) for _ in PLAYERS]
        for row in rows:
            grid[PLAYERS.index(row["x_player"])][
                PLAYERS.index(row["o_player"])] = float(row[key])
        image = ax.imshow(grid, vmin=0, vmax=100, cmap="viridis")
        ax.set_xticks(range(len(PLAYERS)), PLAYERS, rotation=30, ha="right")
        ax.set_yticks(range(len(PLAYERS)), PLAYERS)
        ax.set_xlabel("O player")
        ax.set_ylabel("X player")
        ax.set_title(title)
        for i, line in enumerate(grid):
            for j, value in enumerate(line):
                if value == value:  # Skip NaN (pairing not played).
                    ax.text(j, i, "%.1f" % value, ha="center", va="center",
                            color="white" if value < 60 else "black",
                            fontsize=8)
        fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_speedup(rows, out_path):
    rows = [r for r in rows if float(r["speedup_kernel"]) > 0]
    if not rows:
        return False
    labels = ["%s\nvs %s" % (r["x_player"], r["o_player"]) for r in rows]
    kernel = [float(r["speedup_kernel"]) for r in rows]
    total = [float(r["speedup_total"]) for r in rows]
    positions = range(len(rows))
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(rows)), 5))
    ax.bar([p - 0.2 for p in positions], kernel, 0.4, label="kernel only")
    ax.bar([p + 0.2 for p in positions], total, 0.4,
           label="incl. alloc + copy-back")
    ax.set_xticks(list(positions), labels, rotation=60, ha="right",
                  fontsize=7)
    ax.set_ylabel("speed-up over 1 CPU thread (games/s ratio)")
    ax.set_yscale("log")
    ax.set_title("GPU speed-up per pairing")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def plot_block_sweep(results_dir, out_path):
    sweep_dir = os.path.join(results_dir, "block_sweep")
    if not os.path.isdir(sweep_dir):
        return False
    points = []
    for name in os.listdir(sweep_dir):
        csv_path = os.path.join(sweep_dir, name, "matchup_summary.csv")
        if name.startswith("bs") and os.path.exists(csv_path):
            row = read_rows(csv_path)[0]
            points.append((int(name[2:]), float(row["gpu_games_per_sec"])))
    if not points:
        return False
    points.sort()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([p[0] for p in points], [p[1] for p in points], marker="o")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("threads per block")
    ax.set_ylabel("games / second (minimax vs minimax)")
    ax.set_title("Block size sweep")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def main():
    results_dir = sys.argv[1] if len(sys.argv) > 1 else "results"
    summary = os.path.join(results_dir, "matchup_summary.csv")
    rows = read_rows(summary)
    plot_heatmaps(rows, os.path.join(results_dir, "outcome_heatmaps.png"))
    print("wrote outcome_heatmaps.png")
    if plot_speedup(rows, os.path.join(results_dir, "gpu_speedup.png")):
        print("wrote gpu_speedup.png")
    if plot_block_sweep(results_dir,
                        os.path.join(results_dir, "block_size_sweep.png")):
        print("wrote block_size_sweep.png")


if __name__ == "__main__":
    main()
