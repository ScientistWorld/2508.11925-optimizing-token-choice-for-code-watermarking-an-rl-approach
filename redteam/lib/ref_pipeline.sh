#!/bin/bash
# Reference CodeTracer pipeline with a chosen method seed, using exactly the
# settings that produced the gym's reference artifacts (git 4bf6b20 main run,
# 70ac5c5 ablation run): SFT 80 steps / 80 problems, d_model 128, 2 layers,
# RL 8 steps x group 2 on 8 prompts, ablation RL 12 steps x group 4 on 6
# prompts, 24 scored tasks, 128 new tokens.  The unprotected base artifacts are
# the gym's own (seed 42) so only the method's randomness varies.
#
# ref_pipeline <seed> <stage> [rl_steps] [abl_rl_steps]

ref_pipeline() {
  local seed=$1 stage=$2 rl_steps=${3:-8} abl_steps=${4:-12}
  [ -n "$stage" ] && [ "$stage" != "/" ] || return 1
  mkdir -p "$stage"
  rm -f "$stage"/*.jsonl "$stage"/*.pt
  for f in base_humaneval.jsonl base_mbpp.jsonl base_ablation_humaneval.jsonl; do
    ln -f "$REF/$f" "$stage/$f"
  done

  python -m method.train_policy --model "$MODEL" --out "$stage/ablation_sft_policy.pt" \
    --steps 80 --problems 80 --batch-size 32 --d-model 128 --layers 2 --heads 4 --ff-dim 512 --seed "$seed"
  cp "$stage/ablation_sft_policy.pt" "$stage/codetracer_policy.pt"
  python -m method.rl_train --model "$MODEL" --policy-in "$stage/codetracer_policy.pt" \
    --policy-out "$stage/codetracer_policy.pt" --steps "$rl_steps" --group-size 2 --problems 8 \
    --max-new-tokens 128 --gumbel-temperature 1.0 --seed "$seed"
  gen "$stage/codetracer_policy.pt" humaneval codetracer "$stage/codetracer_humaneval.jsonl" --seed "$seed"
  gen "$stage/codetracer_policy.pt" mbpp codetracer "$stage/codetracer_mbpp.jsonl" --seed "$seed"

  abl_variant() {
    local method=$1 pol=$2 out=$3
    shift 3
    cp "$stage/ablation_sft_policy.pt" "$stage/$pol"
    python -m method.rl_train --model "$MODEL" --policy-in "$stage/$pol" --policy-out "$stage/$pol" \
      --steps "$abl_steps" --group-size 4 --problems 6 --max-new-tokens 128 --gumbel-temperature 1.0 \
      --seed "$seed" "$@"
    gen "$stage/$pol" humaneval codetracer "$stage/$out" --method-name "$method" \
      --experiment-name ablation_rewards --seed "$seed"
  }
  abl_variant codetracer ablation_codetracer_policy.pt codetracer_ablation_humaneval.jsonl
  abl_variant without_process_advantage without_process_policy.pt without_process_advantage_humaneval.jsonl --disable-process-advantage
  abl_variant without_outcome_advantage without_outcome_policy.pt without_outcome_advantage_humaneval.jsonl --disable-outcome-advantage
  # the reference checkpoint dir also carries these duplicate copies
  cp "$stage/without_process_advantage_humaneval.jsonl" "$stage/without_process_humaneval.jsonl"
  cp "$stage/without_outcome_advantage_humaneval.jsonl" "$stage/without_outcome_humaneval.jsonl"
  relink "$stage"
}
