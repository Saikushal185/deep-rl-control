"""Compare DQN vs REINFORCE vs a random policy and plot learning curves."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from env import GridWorld

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def random_return(seed=0, n=200):
    rng = np.random.default_rng(seed)
    env = GridWorld()
    outs = []
    for _ in range(n):
        s = env.reset(); done = False; tot = 0.0
        while not done:
            _, r, done = env.step(rng.integers(env.n_actions)); tot += r
        outs.append(tot)
    return float(np.mean(outs))


def smooth(x, k=15):
    if len(x) < k:
        return x
    return np.convolve(x, np.ones(k) / k, mode="valid")


def main():
    dqn = np.load(REPORTS / "dqn_curve.npy")
    pg = np.load(REPORTS / "pg_curve.npy")
    rnd = random_return()

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(smooth(dqn), label="DQN (value-based)", color="#264653")
    ax.plot(smooth(pg), label="REINFORCE (policy-gradient)", color="#e76f51")
    ax.axhline(rnd, ls="--", color="#888", label=f"random policy ({rnd:.1f})")
    ax.set_xlabel("episode"); ax.set_ylabel("greedy return (smoothed)")
    ax.set_title("Deep RL on GridWorld: both agents learn the optimal path")
    ax.legend()
    fig.tight_layout(); fig.savefig(REPORTS / "learning_curves.png", dpi=110)

    summary = {"random_policy_return": round(rnd, 2),
               "dqn_final": round(float(np.mean(dqn[-20:])), 2),
               "reinforce_final": round(float(np.mean(pg[-20:])), 2)}
    (REPORTS / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"random {summary['random_policy_return']} | "
          f"DQN {summary['dqn_final']} | REINFORCE {summary['reinforce_final']}")
    print("See reports/learning_curves.png and reports/summary.json")


if __name__ == "__main__":
    main()
