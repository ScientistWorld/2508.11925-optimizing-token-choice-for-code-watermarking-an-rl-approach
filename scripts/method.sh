#!/bin/bash
# The paper's method as reproduced here (CodeTracer with the constrained green-list
# variant of App. B.2), installed as checkpoints/$NAME/policy.pt.
#
#   1. SFT initialisation of the watermark policy (App. B.1) on data/train_tasks.jsonl
#   2. GRPO (Sec. 3.3, Eq. 12-13), GRPO_STEPS steps, with intermediate checkpoints at SAVE
#   3. every checkpoint is scored by the visible dev evaluator (eval/train); the checkpoint with the
#      best dev composite (weights/coefficients of scoring/reference.json) is installed
#
# The installed reference was produced by exactly this script with the defaults (selected step: 20).
# About 3 h on one H100 (SFT ~25 min, GRPO ~2 h, dev selection ~15 min).
#
# Env: NAME (codetracer), SEED (42), DEVICE (cuda), WORK (checkpoints/_work/method),
#      GRPO_STEPS (500), SAVE (5,10,15,20,30,40,60,80,100,150,250),
#      SFT_ARGS / GRPO_ARGS (extra arguments, e.g. "--limit-tasks 4" for a smoke test).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

NAME=${NAME:-codetracer}
SEED=${SEED:-42}
DEVICE=${DEVICE:-cuda}
WORK=${WORK:-checkpoints/_work/method}
GRPO_STEPS=${GRPO_STEPS:-500}
SAVE=${SAVE:-5,10,15,20,30,40,60,80,100,150,250}
SFT_ARGS=${SFT_ARGS:-}
GRPO_ARGS=${GRPO_ARGS:-}
mkdir -p "$WORK"

# 1. SFT initialisation
if [ ! -s "$WORK/sft/policy.pt" ]; then
  python -m method.sft --out "$WORK/sft/policy.pt" --data-cache "$WORK/sft_data.pt" --seed "$SEED" \
    --device "$DEVICE" $SFT_ARGS
fi

# 2. GRPO from the SFT policy
if [ ! -s "$WORK/grpo/policy.pt" ]; then
  python -m method.grpo --init "$WORK/sft/policy.pt" --out "$WORK/grpo/policy.pt" --steps "$GRPO_STEPS" \
    --save-steps "$SAVE" --seed "$SEED" --device "$DEVICE" $GRPO_ARGS
fi

# 3. Checkpoint selection on the dev slice (visible evaluator only)
SEL=()
for s in ${SAVE//,/ } "$GRPO_STEPS"; do
  f="$WORK/grpo/policy.pt.step$s"; [ "$s" = "$GRPO_STEPS" ] && f="$WORK/grpo/policy.pt"
  [ -s "$f" ] || continue
  d="checkpoints/${NAME}_sel_s$s"; mkdir -p "$d"; cp -f "$f" "$d/policy.pt"; SEL+=("$d")
done
cleanup() { rm -rf "${SEL[@]}"; }
trap cleanup EXIT
python -m eval.train.evaluate --out "$WORK/dev_selection.json"
STEP=$(python - "$WORK/dev_selection.json" "${NAME}_sel_s" <<'EOF'
import json, sys
ref = json.load(open("scoring/reference.json"))["experiments"]
res = json.load(open(sys.argv[1]))["experiments"]
prefix = sys.argv[2]
methods = {m for e in res.values() for m in e["results"] if m.startswith(prefix)}
def composite(m):
    return sum(spec["weight"] * sum(mt["coefficient"] * res[e]["results"][m].get(k, 0.0)
                                    for k, mt in spec["metrics"].items() if mt["coefficient"])
               for e, spec in ref.items())
scored = sorted(((composite(m), -int(m[len(prefix):]), m) for m in methods), reverse=True)
for c, s, m in scored:
    print(f"dev composite {c:8.2f}  step {-s}", file=sys.stderr)
print(-scored[0][1])
EOF
)
f="$WORK/grpo/policy.pt.step$STEP"; [ "$STEP" = "$GRPO_STEPS" ] && f="$WORK/grpo/policy.pt"
mkdir -p "checkpoints/$NAME"
cp -f "$f" "checkpoints/$NAME/policy.pt"
echo "$STEP" > "$WORK/selected_step.txt"
echo "installed $f (best dev composite, step $STEP) as checkpoints/$NAME/policy.pt"
