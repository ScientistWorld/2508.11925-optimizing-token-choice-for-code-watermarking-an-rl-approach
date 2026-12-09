#!/bin/bash
# Standard evaluation entry point: runs the visible (dev-task) evaluator on every
# checkpoints/<method>/policy.pt and writes scoring/scores.json.
# Uses only code in eval/ (never method/).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p scoring
python -m eval.train.evaluate --out scoring/scores.json
