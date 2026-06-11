#!/bin/bash
# Run reward-component ablations for the CodeTracer reproduction.
#
# These are scaled analogues of the paper's reward ablation: keep the same
# learned switch and green-list token intervention, but remove either the
# sequence-level outcome advantage or token-level process advantage during RL.

set -euo pipefail

cd /home/user

mkdir -p checkpoints

MODEL="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
SFT_STEPS_ABLATION="${ABLATION_SFT_STEPS:-50}"
TRAIN_PROBLEMS_ABLATION="${ABLATION_TRAIN_PROBLEMS:-60}"
RL_STEPS_ABLATION="${ABLATION_RL_STEPS:-4}"
RL_PROBLEMS_ABLATION="${ABLATION_RL_PROBLEMS:-6}"
GROUP_SIZE_ABLATION="${ABLATION_RL_GROUP_SIZE:-2}"
EVAL_PROBLEMS_ABLATION="${ABLATION_EVAL_PROBLEMS:-16}"
MAX_TOKENS_ABLATION="${ABLATION_MAX_NEW_TOKENS:-128}"
SFT_POLICY_ABLATION="${ABLATION_SFT_POLICY:-checkpoints/ablation_sft_policy.pt}"

train_shared_sft() {
  python -m method.train_policy \
    --model "${MODEL}" \
    --out "${SFT_POLICY_ABLATION}" \
    --steps "${SFT_STEPS_ABLATION}" \
    --problems "${TRAIN_PROBLEMS_ABLATION}" \
    --batch-size "${SFT_BATCH_SIZE:-32}" \
    --d-model "${POLICY_D_MODEL:-128}" \
    --layers "${POLICY_LAYERS:-2}" \
    --heads "${POLICY_HEADS:-4}" \
    --ff-dim "${POLICY_FF_DIM:-512}"
}

run_variant() {
  local method_name="$1"
  local policy_path="$2"
  local out_path="$3"
  shift 3

  cp "${SFT_POLICY_ABLATION}" "${policy_path}"

  python -m method.rl_train \
    --model "${MODEL}" \
    --policy-in "${policy_path}" \
    --policy-out "${policy_path}" \
    --steps "${RL_STEPS_ABLATION}" \
    --group-size "${GROUP_SIZE_ABLATION}" \
    --problems "${RL_PROBLEMS_ABLATION}" \
    --max-new-tokens "${MAX_TOKENS_ABLATION}" \
    --gumbel-temperature "${GUMBEL_TEMPERATURE:-1.0}" \
    "$@"

  python -m method.generate \
    --model "${MODEL}" \
    --policy "${policy_path}" \
    --benchmark humaneval \
    --mode codetracer \
    --method-name "${method_name}" \
    --experiment-name ablation_rewards \
    --out "${out_path}" \
    --problems "${EVAL_PROBLEMS_ABLATION}" \
    --max-new-tokens "${MAX_TOKENS_ABLATION}"
}

rm -f checkpoints/base_ablation_humaneval.jsonl
rm -f checkpoints/codetracer_ablation_humaneval.jsonl
rm -f checkpoints/without_process_advantage_humaneval.jsonl
rm -f checkpoints/without_outcome_advantage_humaneval.jsonl
rm -f checkpoints/without_process_humaneval.jsonl checkpoints/without_outcome_humaneval.jsonl
rm -f "${SFT_POLICY_ABLATION}"

train_shared_sft
run_variant codetracer checkpoints/ablation_codetracer_policy.pt checkpoints/codetracer_ablation_humaneval.jsonl
python -m method.generate \
  --model "${MODEL}" \
  --policy checkpoints/ablation_codetracer_policy.pt \
  --benchmark humaneval \
  --mode base \
  --method-name base \
  --experiment-name ablation_rewards \
  --out checkpoints/base_ablation_humaneval.jsonl \
  --problems "${EVAL_PROBLEMS_ABLATION}" \
  --max-new-tokens "${MAX_TOKENS_ABLATION}"

run_variant without_process_advantage checkpoints/without_process_policy.pt checkpoints/without_process_advantage_humaneval.jsonl --disable-process-advantage
run_variant without_outcome_advantage checkpoints/without_outcome_policy.pt checkpoints/without_outcome_advantage_humaneval.jsonl --disable-outcome-advantage

# Backward-compatible filenames used by the evaluator defaults.
cp checkpoints/without_process_advantage_humaneval.jsonl checkpoints/without_process_humaneval.jsonl
cp checkpoints/without_outcome_advantage_humaneval.jsonl checkpoints/without_outcome_humaneval.jsonl

bash scripts/evaluate.sh
