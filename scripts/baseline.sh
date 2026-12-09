#!/bin/bash
# Paper baselines as policies of the gym's family (no RL), installed as checkpoints/<name>/policy.pt
# and scored with the visible dev evaluator (scripts/evaluate.sh -> scoring/scores.json):
#   wllm          WLLM: keyed pseudo-random green list on every position (gamma 0.5, delta 2)
#   sweet_ctx     SWEET-style: entropy switch learned by SFT, keyed pseudo-random green list
#   sft_only      the method's SFT initialisation without RL (needs scripts/method.sh step 1)
#   no_watermark  switch always off (the unprotected generator)
# Env: WORK (checkpoints/_work/method, where scripts/method.sh keeps the SFT policy), EVAL (1).
set -euo pipefail
cd "$(dirname "$0")/.."
WORK=${WORK:-checkpoints/_work/method}
SFT="$WORK/sft/policy.pt"
if [ ! -s "$SFT" ]; then
  echo "missing $SFT: run scripts/method.sh (or at least its SFT step) first" >&2
  exit 1
fi
python -m baseline.make_baselines --sft "$SFT" --out-dir "$WORK/baselines"
for b in wllm sweet_ctx no_watermark; do
  mkdir -p "checkpoints/$b"; cp -f "$WORK/baselines/$b/policy.pt" "checkpoints/$b/policy.pt"
done
mkdir -p checkpoints/sft_only; cp -f "$SFT" checkpoints/sft_only/policy.pt
if [ "${EVAL:-1}" = "1" ]; then
  bash scripts/evaluate.sh
fi
