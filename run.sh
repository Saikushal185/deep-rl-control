#!/usr/bin/env bash
# Build the GridWorld, train DQN and REINFORCE, then compare to a random policy.
set -e
cd "$(dirname "$0")"

pip install -r requirements.txt
python3 src/generate_data.py
python3 src/dqn.py
python3 src/reinforce.py
python3 src/compare.py
echo ""
echo "See reports/learning_curves.png and reports/summary.json"
