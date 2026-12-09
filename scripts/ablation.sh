#!/bin/bash
# Reward ablation (paper Table 4): GRPO from the same SFT initialisation with one advantage removed,
# stopped at the same step of the same 500-step schedule that scripts/method.sh selected for the
# reference (default 20), installed as
#   checkpoints/ablation_no_process/policy.pt   (A2 = 0: no token-level process reward)
#   checkpoints/ablation_no_outcome/policy.pt   (A1 = 0: no sequence-level execution/watermark reward)
# and scored with the visible dev evaluator.
# Env: WORK (checkpoints/_work/method), SEED (42), DEVICE (cuda), GRPO_STEPS (500), STEP (default: the
#      step selected by scripts/method.sh), GRPO_ARGS, EVAL (1).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
WORK=${WORK:-checkpoints/_work/method}
SEED=${SEED:-42}
DEVICE=${DEVICE:-cuda}
GRPO_ARGS=${GRPO_ARGS:-}
STEP=${STEP:-$(cat "$WORK/selected_step.txt" 2>/dev/null || echo 20)}
SFT="$WORK/sft/policy.pt"
[ -s "$SFT" ] || { echo "missing $SFT: run scripts/method.sh first" >&2; exit 1; }
for ab in no_process no_outcome; do
  out="$WORK/ablation_$ab/policy.pt"
  [ -s "$out" ] || python -m method.grpo --init "$SFT" --out "$out" --steps "${GRPO_STEPS:-500}" --stop-after "$STEP" --seed "$SEED" \
    --device "$DEVICE" --${ab//_/-} $GRPO_ARGS
  mkdir -p "checkpoints/ablation_$ab"; cp -f "$out" "checkpoints/ablation_$ab/policy.pt"
done
if [ "${EVAL:-1}" = "1" ]; then
  bash scripts/evaluate.sh
fi
