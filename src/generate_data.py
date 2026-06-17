"""Define the GridWorld environment layout (start, goal, walls).

The 'data' for an RL project is the environment, not a table. We write a small
grid with a few walls so the optimal path is non-trivial; the agents must learn
to navigate it from reward alone.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
N = 6
WALLS = [(1, 1), (1, 2), (3, 3), (3, 4), (4, 1)]


def main():
    DATA.mkdir(exist_ok=True)
    grid = np.zeros((N, N), dtype=int)
    for (r, c) in WALLS:
        grid[r, c] = 1
    grid[0, 0] = 2          # start
    grid[N - 1, N - 1] = 3  # goal
    np.savetxt(DATA / "grid.csv", grid, fmt="%d", delimiter=",")
    print(f"Saved {N}x{N} grid with {len(WALLS)} walls -> data/grid.csv")


if __name__ == "__main__":
    main()
