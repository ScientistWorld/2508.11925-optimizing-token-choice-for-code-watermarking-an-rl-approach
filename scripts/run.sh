#!/bin/bash
# Final verification job (1 GPU, ~25 min):
#   1. the scored entry points on the reference alone (checkpoints/codetracer), with the final
#      evaluator code -> scoring/scores_test.json, scores_train.json, scores.json
#   2. check that the hidden-test values equal those of the hardening run's solo evaluation
#   3. smoke test of the packaged pipeline scripts (method.sh, baseline.sh, ablation.sh) with tiny
#      settings in a scratch work dir; everything they install is removed afterwards
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
L=logs/hardening/verify; SM=tmp/smoke_pipeline
rm -rf $L $SM; mkdir -p $L
t() { echo "[verify $(date +%H:%M:%S)] $*"; }
cleanup() {
  for d in checkpoints/*/; do n=$(basename "$d"); case "$n" in _*|codetracer) ;; *) rm -rf "checkpoints/$n" ;; esac; done
  rm -rf $SM
}
trap cleanup EXIT
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv || true
t "cpus=$(nproc) methods installed: $(ls checkpoints | tr '\n' ' ')"

t "1. scored entry points, reference alone"
bash scripts/evaluate_test.sh > $L/test.log 2>&1; t "evaluate_test.sh rc=$?"
bash scripts/evaluate_train.sh > $L/train.log 2>&1; t "evaluate_train.sh rc=$?"
bash scripts/evaluate.sh > $L/dev.log 2>&1; t "evaluate.sh rc=$?"
grep -hE "unprotected|codetracer:|FAILED|rejected" $L/test.log $L/train.log | cut -c1-400

t "2. determinism check against the hardening run"
python - <<'EOF'
import json
for s in ("test", "train"):
    new = json.load(open(f"scoring/scores_{s}.json"))["experiments"]
    old = json.load(open(f"redteam/hardening/results/final_scores_{s}.json"))["experiments"]
    same = all(new[e]["results"]["codetracer"] == old[e]["results"]["codetracer"] for e in old)
    print(s, "identical to the hardening solo run" if same else f"DIFFERS: {new} vs {old}")
EOF
python -m redteam.hardening.composite scoring/scores_test.json

t "3. pipeline smoke test"
SMOKE_SFT="--limit-tasks 8 --samples-per-prompt 1 --epochs 0.05 --d-model 64 --layers 1 --heads 2 --ff-dim 128 --batch-size 64"
SMOKE_GRPO="--limit-tasks 8 --prompts-per-step 2 --generations 4 --max-new-tokens 64"
NAME=smoke WORK=$SM GRPO_STEPS=2 SAVE=1 SFT_ARGS="$SMOKE_SFT" GRPO_ARGS="$SMOKE_GRPO" \
  timeout 1500 bash scripts/method.sh > $L/smoke_method.log 2>&1; t "method.sh rc=$?"
grep -E "^\[|dev composite|installed|Error|error" $L/smoke_method.log | tail -12 | cut -c1-300
EVAL=0 WORK=$SM timeout 600 bash scripts/baseline.sh > $L/smoke_baseline.log 2>&1; t "baseline.sh rc=$?"
tail -2 $L/smoke_baseline.log | cut -c1-300
EVAL=0 WORK=$SM STEP=1 GRPO_STEPS=2 GRPO_ARGS="$SMOKE_GRPO" timeout 900 bash scripts/ablation.sh > $L/smoke_ablation.log 2>&1
t "ablation.sh rc=$?"; grep -E "saved|Error|error" $L/smoke_ablation.log | tail -4 | cut -c1-300
ls checkpoints | tr '\n' ' '; echo
cleanup
t "after cleanup: $(ls checkpoints | tr '\n' ' ')"
t "done"
