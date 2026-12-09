#!/bin/bash
# Run the visible train and held-out test scoring slices against all saved
# method artifacts under the checkpoint directory.

set -euo pipefail

cd /home/user

bash scripts/evaluate_train.sh /home/user/checkpoints
bash scripts/evaluate_test.sh /home/user/checkpoints
