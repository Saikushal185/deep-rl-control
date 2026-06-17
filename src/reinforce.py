"""REINFORCE (Monte-Carlo policy gradient) on GridWorld.

A policy network outputs action probabilities; we sample trajectories and push
up the log-probability of actions weighted by the (baseline-subtracted) return:
    ∇J = E[ Σ_t ∇log π(aₜ|sₜ) · (Gₜ − b) ]
This is the policy-based counterpart to DQN's value-based learning. A simple
running-mean baseline reduces gradient variance.
"""
import json
from pathlib import Path

import numpy as np

from env import GridWorld
from nets import MLP, gather, sgd_step, zero_grad
from autograd import Tensor

ROOT = Path(__file__).resolve().parents[1]
GAMMA, LR, EPISODES = 0.95, 0.1, 600


def softmax_np(x):
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()


def greedy_return(env, pol, max_steps=40):
    s = env.reset(); total = 0.0
    for _ in range(max_steps):
        a = int(pol.forward(s[None, :]).data.argmax())
        s, r, done = env.step(a); total += r
        if done:
            break
    return total


def train(seed=0):
    rng = np.random.default_rng(seed)
    env = GridWorld()
    pol = MLP(env.n_features, 32, env.n_actions, seed=seed)
    baseline = 0.0
    curve = []
    for ep in range(EPISODES):
        s = env.reset(); done = False
        S, A, Rs = [], [], []
        while not done:
            p = softmax_np(pol.forward(s[None, :]).data[0])
            a = int(rng.choice(env.n_actions, p=p))
            s2, r, done = env.step(a)
            S.append(s); A.append(a); Rs.append(r); s = s2
        # discounted returns
        G = np.zeros(len(Rs)); acc = 0.0
        for t in reversed(range(len(Rs))):
            acc = Rs[t] + GAMMA * acc
            G[t] = acc
        baseline = 0.9 * baseline + 0.1 * G.mean()
        adv = G - baseline   # centering as a variance-reducing baseline
        Sx = np.array(S); Ax = np.array(A)
        zero_grad(pol.params())
        logp = gather(pol.forward(Sx).softmax(axis=1).log(), Ax)
        loss = (logp * Tensor(-adv)).sum() * (1.0 / len(Rs))
        loss.backward()
        sgd_step(pol.params(), LR)
        curve.append(greedy_return(env, pol))
    return pol, curve


def main():
    pol, curve = train(seed=0)
    (ROOT / "reports").mkdir(exist_ok=True)
    np.save(ROOT / "reports" / "pg_curve.npy", np.array(curve))
    final = float(np.mean([greedy_return(GridWorld(), pol) for _ in range(5)]))
    metrics = {"reinforce_final_greedy_return": round(final, 2),
               "episodes": EPISODES, "gamma": GAMMA}
    (ROOT / "reports" / "pg_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"REINFORCE trained: final greedy return {final:.2f}  (curve -> reports/pg_curve.npy)")


if __name__ == "__main__":
    main()
