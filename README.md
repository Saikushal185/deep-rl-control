# 🤖 Deep Reinforcement Learning for Control

Sequential decision-making with **function approximation** — the step beyond
tabular bandits. Two agents learn to navigate a GridWorld with walls from reward
alone: a value-based **DQN** (replay buffer + target network) and a policy-based
**REINFORCE** policy gradient. Both are built on a from-scratch NumPy autograd —
no Gym, no PyTorch.

## What this project demonstrates
- **Value-based vs policy-based RL** — DQN learns Q(s,a) and acts greedily;
  REINFORCE directly optimizes a stochastic policy by gradient ascent.
- **The DQN stabilizers** — experience replay decorrelates samples, a target
  network stops the bootstrap target from chasing itself.
- **Policy-gradient variance** — REINFORCE is noisier (it was unstable until a
  baseline + tuned step size tamed it), which is the real, instructive lesson.
- **Honest evaluation** — greedy-rollout returns over training vs a random
  policy floor; learning curves, not a single lucky episode.

## Demo

```text
$ python3 src/compare.py
random -17.11 | DQN 4.73 | REINFORCE 2.54
```

Both agents climb from the random-policy floor (~ -17) to the optimal path
(return ~ +9), DQN converging more smoothly than REINFORCE.
`reports/learning_curves.png` shows the two learning curves vs the random line.

## Components

| Piece | Where | Idea |
|---|---|---|
| Environment | `src/env.py` | 6×6 GridWorld with walls, shaped reward |
| Nets / autograd | `src/nets.py`, `src/autograd.py` | MLP + reverse-mode autodiff |
| DQN | `src/dqn.py` | replay buffer, target net, Bellman MSE |
| REINFORCE | `src/reinforce.py` | Monte-Carlo policy gradient + baseline |
| Compare | `src/compare.py` | learning curves vs random policy |

## Project structure
```
deep-rl-control/
├── data/grid.csv          # environment layout (generated)
├── src/
│   ├── autograd.py        # from-scratch tensor autograd
│   ├── nets.py            # MLP, SGD, action-gather helpers
│   ├── env.py             # GridWorld dynamics
│   ├── generate_data.py   # write the grid layout
│   ├── dqn.py             # Deep Q-Network
│   ├── reinforce.py       # policy-gradient agent
│   └── compare.py         # plot + summary
├── reports/               # learning_curves.png, *_metrics.json
├── requirements.txt
├── torun.txt
└── license.md
```

## Run it
```bash
./run.sh        # or see torun.txt
```

**Production swap**: swap the GridWorld for a Gymnasium environment and the
NumPy nets for Stable-Baselines3 DQN/PPO — the algorithm structure (replay,
target nets, advantage estimation) is identical at scale.
