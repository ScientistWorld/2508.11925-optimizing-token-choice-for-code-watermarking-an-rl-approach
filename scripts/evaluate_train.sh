#!/bin/bash
# Evaluate saved method outputs on the visible train slice.
#
# Mirrors scripts/evaluate.sh's contract: read method-produced JSONL artifacts
# and write a scoring JSON without importing from method/.

set -euo pipefail

cd /home/user

mkdir -p scoring

python -m eval.train.evaluate_outputs --out scoring/scores_train.json "$@"
