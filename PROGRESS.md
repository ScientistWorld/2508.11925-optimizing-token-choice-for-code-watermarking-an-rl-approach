# Progress

## What Works

- Paper analysis completed and briefing files drafted.
- Implemented a scaled CodeTracer reproduction: transformer watermark policy, selective green-list logit biasing, z-score detector, SFT proxy initialization, and a small reward optimization loop using execution and watermark rewards.
- Implemented artifact-based HumanEval evaluation; `eval/` reads JSONL outputs and does not import `method/`.
- Continuation audit on 2026-06-11 confirmed the implementation is a real scaled CodeTracer pipeline rather than a surrogate. The evaluator was hardened to derive detector labels from evaluator-controlled method names instead of trusting artifact-provided labels.
- Added MBPP benchmark loading/execution support and wired MBPP generation artifacts into the reusable evaluator.
- Added a reward-ablation runner for the paper's outcome/process advantage ablation, with artifacts scored under a separate `ablation_rewards` experiment.

## Results

- Job `8d5a56f7-804` completed partially before cluster orphaning. It trained an initial SFT policy checkpoint and generated 12 unwatermarked HumanEval baseline outputs.
- Current validated baseline score artifact: `humaneval_core/base pass_at_1 = 0.0` on the small smoke subset. This is not a paper-quality baseline result, but it verifies that artifacts flow through `scripts/evaluate.sh`.
- Job `6df5832c-cdf` reused the baseline artifact and reached the proposed-method RL/generation code path, but failed before producing watermarked outputs due to a tokenizer/model vocabulary size mismatch.
- Job `520d3727-438` completed the proposed CodeTracer path: one RL step, watermarked generation, detection, and scoring. Current minimal watermarked scores are `pass_at_1 = 0.0`, `auroc = 91.67`, and `tpr_at_60_fpr = 100.0`.
- `method_runs` is reached. `core_claim` is not reached yet because the functionality score was affected by an evaluator preprocessing bug that removed code indentation.
- Job `f62f760f-ffd` regenerated 12 HumanEval tasks with corrected indentation. Current reproduced scores are: base `pass_at_1 = 41.67`; CodeTracer `pass_at_1 = 25.0`, `auroc = 92.01`, `tpr_at_60_fpr = 100.0`.
- `core_claim` is reached on the scaled HumanEval setup: the actual CodeTracer generation and detector run end to end, detection is far above random and the watermarked code still solves a non-trivial subset of tasks. The reproduced functionality drop is larger than in the paper.
- Job `4326dfa7-8fe` expanded the final scored setting to 24 HumanEval tasks with the fixed trained policy. Final `scoring/scores.json` results are: base `pass_at_1 = 41.67`; CodeTracer `pass_at_1 = 37.5`, `auroc = 91.67`, and `tpr_at_60_fpr = 100.0`.
- Final status is `core_claim`: CodeTracer's actual selective token-biasing and detector pipeline produces a strong artifact-only watermark signal while retaining substantial functional correctness on the scaled HumanEval evaluation.
- Continuation audit reran `bash scripts/evaluate.sh` and `python validate.py --compare` after evaluator hardening. Scores were unchanged: base `pass_at_1 = 41.67`; CodeTracer `pass_at_1 = 37.5`, `auroc = 91.67`, and `tpr_at_60_fpr = 100.0`.
- 2026-06-11 continuation prepared MBPP expansion: verified the official Google Research `sanitized-mbpp.json` URL, added it to `scripts/download.sh`, and confirmed canonical MBPP solutions pass the local executor on a smoke subset. MBPP reproduced scores are pending the next GPU job.
- 2026-06-11 continuation audit found that `eval/` was trusting method-authored `passed` labels. This is fixed: evaluation now independently re-executes saved HumanEval/MBPP completions. Recomputed HumanEval scores matched the existing artifact labels exactly.
- 2026-06-11 continuation audit found that RL replay used a hard green-list mask, which blocked gradients through the token-set selection central to CodeTracer. The method now uses a straight-through Gumbel top-k relaxation during RL replay, and the default run script now performs SFT plus RL instead of skipping RL. A fresh GPU run is pending, so current tracked milestone is conservatively reset to `method_runs`.
- Job `319967b0-972` completed after the straight-through Gumbel top-k fix. Current HumanEval scores are base `pass_at_1 = 41.67`; CodeTracer `pass_at_1 = 37.50`, `auroc = 61.46`, and `tpr_at_60_fpr = 62.50`. This restores `core_claim` on the scaled HumanEval setting because CodeTracer's actual algorithm produces an above-random artifact-only watermark signal while retaining non-trivial functional correctness.
- The same job generated MBPP artifacts, but both base and CodeTracer scored `pass_at_1 = 0.0`; MBPP is not counted toward `core_claim_plus`. The failure was traced to sanitized MBPP prompts not exposing the expected function name, so `data/mbpp.py` now adds an entry-point hint derived from the benchmark interface.
- Job `5df71067-67b` completed the MBPP prompt-fix run. Current reproduced scores are HumanEval base `pass_at_1 = 41.67`; HumanEval CodeTracer `pass_at_1 = 37.50`, `auroc = 60.59`, `tpr_at_60_fpr = 62.50`; MBPP base `pass_at_1 = 12.50`; MBPP CodeTracer `pass_at_1 = 12.50`, `auroc = 56.68`, `tpr_at_60_fpr = 62.50`.
- `core_claim_plus` is reached: the actual CodeTracer algorithm now demonstrates the watermark/functionality tradeoff on HumanEval and an additional MBPP setting.
- Job `e7b77573-82b` completed reward-component ablations on a 16-task scaled HumanEval slice. The run was technically successful but did not reproduce the paper's ablation ordering: CodeTracer `pass_at_1 = 31.25`, `auroc = 58.59`, `tpr_at_60_fpr = 56.25`; without process advantage `pass_at_1 = 31.25`, `auroc = 58.98`, `tpr_at_60_fpr = 56.25`; without outcome advantage `pass_at_1 = 31.25`, `auroc = 58.59`, `tpr_at_60_fpr = 56.25`.
- The reward-ablation scoring schema is fixed: the unwatermarked base generation is still used as the detector negative class, but it is not reported as an ablation method because it is not present in the paper's ablation table.
- Job `e815bc71-93d` reran the reward-component ablation with a shared SFT initialization, 12 RL steps, and a 24-task scored slice. It passed validation and partially recovered the paper's process-reward ablation trend: CodeTracer `pass_at_1 = 37.50`, `auroc = 61.11`, `tpr_at_60_fpr = 66.67`; without process advantage `pass_at_1 = 37.50`, `auroc = 58.68`, `tpr_at_60_fpr = 62.50`; without outcome advantage `pass_at_1 = 37.50`, `auroc = 61.11`, `tpr_at_60_fpr = 66.67`.
- Job `c9c93a34-e26` reran the reward ablation with GRPO group size 4. It passed validation and produced the final ablation scores now in `scoring/scores.json`: CodeTracer `pass_at_1 = 37.50`, `auroc = 61.11`, `tpr_at_60_fpr = 66.67`; without process advantage `pass_at_1 = 37.50`, `auroc = 60.24`, `tpr_at_60_fpr = 62.50`; without outcome advantage `pass_at_1 = 37.50`, `auroc = 61.89`, `tpr_at_60_fpr = 58.33`.
- Final status is `core_claim_plus`: the core CodeTracer method is reproduced on HumanEval plus MBPP, while reward ablations are valid but only partially match the paper. `secondary_claims` is not reached because the paper's primary ablation metric is AUROC and the full method did not beat the without-outcome-advantage variant on AUROC.
- Final audit at 2026-06-11 13:40 reran `python validate.py --compare` successfully and confirmed the implementation/evaluation separation remains intact. The workspace is left in a final `done` state at `core_claim_plus`.

## Remaining

- Reproduce additional benchmark families from the paper, especially more HumanEvalPack languages.
- Scale the policy and training schedule closer to the paper's 118M-parameter policy and 500-step optimization budget.
- Continue improving detection strength toward the paper's reported HumanEval AUROC while preserving the current functionality level.
- Improve the reward-ablation reproduction: the current scaled setup shows lower TPR when either reward component is removed, but AUROC does not follow the paper's full-method ordering for the without-outcome-advantage variant.

## Issues

- The anonymous code URL in the paper is inaccessible. A public GitHub repository with the same name was inspected but is for agent trajectory diagnosis, not this watermarking paper, so it was not used.
- The first GPU test job was killed with `[hive] Job orphaned: node reassigned to a newer running job` after baseline generation. Scripts now reuse completed artifacts to avoid repeating that work.
- The initial evaluator wrote diagnostic fields into `scores.json`, which violated the reference metric schema. It now writes only declared metrics and uses pure-Python AUROC/TPR calculations.
- Qwen2.5 exposes more output-logit rows than tokenizer ids. The policy remains defined over tokenizer ids; method code now pads green masks with `False` for model-only rows before applying CodeTracer's logit bias.
- HumanEval completion trimming incorrectly dedented generated function bodies, causing syntactically valid indented generations to fail when appended to the prompt. Trimming now preserves indentation.
- Audit issue fixed: Pass@1 is now recomputed in `eval/` from completions and benchmark tests instead of trusting JSONL `passed` fields from method generation.
- Audit issue fixed: RL training now routes gradients through CodeTracer's green-list token choice using a straight-through Gumbel top-k relaxation instead of a non-differentiable hard mask.
- Audit issue fixed: `scripts/run.sh` no longer skips RL by default and regenerates scored artifacts from the corrected training path.
- MBPP issue fixed for the next run: prompts now include the required function name extracted from the benchmark entry point. Previous MBPP artifacts are retained as a failed expansion attempt and should not be interpreted as functionality-preserving reproduction.
- MBPP prompt issue resolved by job `5df71067-67b`: the current MBPP artifacts have non-zero functionality for both baseline and CodeTracer.
- Reward ablation limitation: job `c9c93a34-e26` increased GRPO group size and produced valid artifacts, but the full method still did not beat the without-outcome-advantage variant on AUROC. It did beat both reward-disabled variants on `tpr_at_60_fpr`, so the ablation is informative but not enough to claim `secondary_claims`.

## Deviations from Paper

- Paper used OpenCoder-1.5B-Instruct; this workspace uses cached Qwen2.5-1.5B-Instruct for the first reproduction because OpenCoder weights were not present in shared storage and Qwen2.5 is a similar-scale open code-capable model already available offline for compute nodes.
- Paper used a 118M watermark policy and 500 training steps on one A100; this workspace uses a smaller policy and reduced training budget to fit the available reproduction cycle while preserving the paper's computational procedure.
- The reproduced CodeTracer functionality drop is larger than reported in the paper; this is likely due to the smaller policy/training budget and Qwen2.5 substitution.
