"""A tiny deterministic GridWorld with walls.

State  : agent (row, col), returned as normalized features [r/(N-1), c/(N-1)].
Actions: 0=up 1=down 2=left 3=right.
Reward : +10 at goal, -1 for bumping a wall/boundary (no move), -0.1 per step.
Episode ends at the goal or after `max_steps`. Solving it needs the agent to
learn a value/policy over continuous-ish features with a neural net (function
approximation) — the point of *deep* RL versus a lookup table.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MOVES = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}


class GridWorld:
    def __init__(self, max_steps=40):
        grid = np.loadtxt(ROOT / "data" / "grid.csv", delimiter=",", dtype=int)
        self.N = grid.shape[0]
        self.walls = set(map(tuple, np.argwhere(grid == 1)))
        self.start = (0, 0)
        self.goal = (self.N - 1, self.N - 1)
        self.max_steps = max_steps
        self.n_actions = 4
        self.n_features = 2

    def reset(self):
        self.pos = self.start
        self.t = 0
        return self._obs()

    def _obs(self):
        r, c = self.pos
        return np.array([r / (self.N - 1), c / (self.N - 1)], dtype=np.float64)

    def step(self, a):
        self.t += 1
        dr, dc = MOVES[a]
        nr, nc = self.pos[0] + dr, self.pos[1] + dc
        reward = -0.1
        if not (0 <= nr < self.N and 0 <= nc < self.N) or (nr, nc) in self.walls:
            nr, nc = self.pos            # blocked: stay put
            reward = -1.0
        self.pos = (nr, nc)
        done = self.pos == self.goal
        if done:
            reward = 10.0
        done = done or self.t >= self.max_steps
        return self._obs(), reward, done

    def obs_of(self, r, c):
        return np.array([r / (self.N - 1), c / (self.N - 1)], dtype=np.float64)
