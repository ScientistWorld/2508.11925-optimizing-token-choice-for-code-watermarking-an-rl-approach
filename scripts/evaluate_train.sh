#!/bin/bash
# Visible train-slice evaluation: same protocol as the hidden test, on the dev
# tasks in eval/train/. Scores every checkpoints/<method>/policy.pt and writes
# scoring/scores_train.json.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m eval.train.evaluate --out scoring/scores_train.json
