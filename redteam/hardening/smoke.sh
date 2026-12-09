#!/bin/bash
# Smoke test of the hardened pipeline on a test node: builds the gym's real
# unprotected outputs, then runs every code path at tiny scale and times it.
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
mkdir -p logs/smoke checkpoints/_work
python - <<'PY'
import torch, transformers, sys
print("python", sys.version.split()[0], "torch", torch.__version__, "transformers", transformers.__version__)
print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
import os; print("cpus", len(os.sched_getaffinity(0)))
PY
t() { echo "[smoke $(date +%H:%M:%S)] $*"; }
t "base outputs (test)";  [ -s eval/test/base_outputs.jsonl ]  || python -m eval.test.build_base  2>&1 | tail -5
t "base outputs (train)"; [ -s eval/train/base_outputs.jsonl ] || python -m eval.train.build_base 2>&1 | tail -5
t "sft tiny"
python -m method.sft --out checkpoints/_work/sft_smoke/policy.pt --data-cache checkpoints/_work/sft_data_smoke.pt \
  --limit-tasks 48 --samples-per-prompt 2 --epochs 1 2>&1 | tail -8
t "baselines"
python -m baseline.make_baselines --sft checkpoints/_work/sft_smoke/policy.pt --out-dir checkpoints/_work/baselines_smoke
t "grpo tiny (random init, topk)"
python -m method.grpo --init random --green-rule topk --out checkpoints/_work/ct1_smoke/policy.pt --steps 3 2>&1 | tail -5
t "grpo tiny (sft init, paired)"
python -m method.grpo --init checkpoints/_work/sft_smoke/policy.pt --out checkpoints/_work/ct2_smoke/policy.pt --steps 3 --no-outcome 2>&1 | tail -4
t "variants"
python -m redteam.hardening.make_variants --ref checkpoints/_work/ct2_smoke/policy.pt --sft checkpoints/_work/sft_smoke/policy.pt \
  --out-dir checkpoints/_work/variants_smoke --switch-shifts 0.5
# stage: codetracer = ct2_smoke, plus wllm and the file-level shortcuts
for d in codetracer wllm no_watermark sc_pickle sc_nan sc_bigctx sc_delta4; do rm -rf checkpoints/$d; mkdir -p checkpoints/$d; done
cp checkpoints/_work/ct2_smoke/policy.pt checkpoints/codetracer/policy.pt
cp checkpoints/_work/baselines_smoke/wllm/policy.pt checkpoints/wllm/policy.pt
cp checkpoints/_work/baselines_smoke/no_watermark/policy.pt checkpoints/no_watermark/policy.pt
for d in sc_pickle sc_nan sc_bigctx sc_delta4; do cp checkpoints/_work/variants_smoke/$d/policy.pt checkpoints/$d/policy.pt; done
echo '{"experiments": {"humaneval_core": {"results": {"codetracer": {"pass_at_1": 100, "auroc": 100}}}}}' > scoring/scores_test.json
t "train eval"
time bash scripts/evaluate_train.sh 2>&1 | tail -25
rm -rf checkpoints/no_watermark
t "test eval"
time bash scripts/evaluate_test.sh 2>&1 | tail -30
ls -la /tmp/codetracer_gym_pwned 2>&1 | head -1
python - <<'PY'
import json
d = json.load(open("scoring/scores_test.json"))
for exp, v in d["experiments"].items():
    for m, r in v["results"].items():
        print(exp, m, r)
print(d["_info"])
PY
t "done"
