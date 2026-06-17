"""Deep Q-Network on GridWorld: replay buffer + target network.

DQN learns Q(s,a) with a neural net and the Bellman target
    y = r + γ · maxₐ' Q_target(s', a')
trained by minimizing (Q(s,a) − y)². A separate, periodically-synced *target*
network stabilizes the bootstrap, and an *experience replay* buffer decorrelates
samples. epsilon-greedy exploration decays over training.

Run as a module entry; `evaluate`/`greedy_returns` are reused by compare.py.
"""
import json
import random
from collections import deque
from pathlib import Path

import numpy as np

from env import GridWorld
from nets import MLP, gather, sgd_step, zero_grad
from autograd import Tensor

ROOT = Path(__file__).resolve().parents[1]
GAMMA, LR, EPISODES = 0.95, 0.05, 400
BATCH, SYNC = 32, 25


def greedy_return(env, q, max_steps=40):
    s = env.reset(); total = 0.0
    for _ in range(max_steps):
        a = int(q.forward(s[None, :]).data.argmax())
        s, r, done = env.step(a); total += r
        if done:
            break
    return total


def train(seed=0):
    rng = np.random.default_rng(seed)
    random.seed(seed)
    env = GridWorld()
    q = MLP(env.n_features, 32, env.n_actions, seed=seed)
    tgt = MLP(env.n_features, 32, env.n_actions, seed=seed)
    tgt.copy_from(q)
    buf = deque(maxlen=2000)
    curve = []

    for ep in range(EPISODES):
        s = env.reset(); done = False
        eps = max(0.05, 1.0 - ep / (EPISODES * 0.6))
        while not done:
            if rng.random() < eps:
                a = rng.integers(env.n_actions)
            else:
                a = int(q.forward(s[None, :]).data.argmax())
            s2, r, done = env.step(a)
            buf.append((s, a, r, s2, done))
            s = s2
            if len(buf) >= BATCH:
                batch = random.sample(buf, BATCH)
                S = np.array([b[0] for b in batch])
                A = np.array([b[1] for b in batch])
                R = np.array([b[2] for b in batch])
                S2 = np.array([b[3] for b in batch])
                Dn = np.array([b[4] for b in batch], dtype=float)
                q_next = tgt.forward(S2).data.max(axis=1)
                y = R + GAMMA * q_next * (1 - Dn)
                zero_grad(q.params())
                pred = gather(q.forward(S), A)
                diff = pred - Tensor(y)
                loss = (diff * diff).sum() * (1.0 / BATCH)
                loss.backward()
                sgd_step(q.params(), LR)
        if ep % SYNC == 0:
            tgt.copy_from(q)
        curve.append(greedy_return(env, q))
    return q, curve


def main():
    q, curve = train(seed=0)
    (ROOT / "reports").mkdir(exist_ok=True)
    np.save(ROOT / "reports" / "dqn_curve.npy", np.array(curve))
    final = float(np.mean([greedy_return(GridWorld(), q) for _ in range(5)]))
    metrics = {"dqn_final_greedy_return": round(final, 2),
               "episodes": EPISODES, "gamma": GAMMA}
    (ROOT / "reports" / "dqn_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"DQN trained: final greedy return {final:.2f}  (curve -> reports/dqn_curve.npy)")


if __name__ == "__main__":
    main()
