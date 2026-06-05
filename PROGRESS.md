# Progress

## What Works

- Paper analysis completed and briefing files drafted.
- Implemented a scaled CodeTracer reproduction: transformer watermark policy, selective green-list logit biasing, z-score detector, SFT proxy initialization, and a small reward optimization loop using execution and watermark rewards.
- Implemented artifact-based HumanEval evaluation; `eval/` reads JSONL outputs and does not import `method/`.

## Results

- Job `8d5a56f7-804` completed partially before cluster orphaning. It trained an initial SFT policy checkpoint and generated 12 unwatermarked HumanEval baseline outputs.
- Current validated baseline score artifact: `humaneval_core/base pass_at_1 = 0.0` on the small smoke subset. This is not a paper-quality baseline result, but it verifies that artifacts flow through `scripts/evaluate.sh`.
- Job `6df5832c-cdf` reused the baseline artifact and reached the proposed-method RL/generation code path, but failed before producing watermarked outputs due to a tokenizer/model vocabulary size mismatch.
- The proposed CodeTracer run has not completed yet; `method_runs` is not claimed.

## Remaining

- Run the submitted job, inspect `scores.json`, and iterate if detectability or functionality is broken.
- Complete a minimal CodeTracer watermarked run with one RL step and a small HumanEval subset, then inspect AUROC/TPR and functionality.
- Expand beyond the minimal HumanEval smoke run toward larger HumanEval coverage, MBPP, and reward ablations if budget allows.

## Issues

- The anonymous code URL in the paper is inaccessible. A public GitHub repository with the same name was inspected but is for agent trajectory diagnosis, not this watermarking paper, so it was not used.
- The first GPU test job was killed with `[hive] Job orphaned: node reassigned to a newer running job` after baseline generation. Scripts now reuse completed artifacts to avoid repeating that work.
- The initial evaluator wrote diagnostic fields into `scores.json`, which violated the reference metric schema. It now writes only declared metrics and uses pure-Python AUROC/TPR calculations.
- Qwen2.5 exposes more output-logit rows than tokenizer ids. The policy remains defined over tokenizer ids; method code now pads green masks with `False` for model-only rows before applying CodeTracer's logit bias.

## Deviations from Paper

- Paper used OpenCoder-1.5B-Instruct; this workspace uses cached Qwen2.5-1.5B-Instruct for the first reproduction because OpenCoder weights were not present in shared storage and Qwen2.5 is a similar-scale open code-capable model already available offline for compute nodes.
- Paper used a 118M watermark policy and 500 training steps on one A100; the first smoke job uses a smaller policy and fewer steps to validate the actual pipeline before scaling.
