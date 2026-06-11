# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-11 10:02] - core_claim
- Verified the scaled CodeTracer pipeline on HumanEval: the frozen LLM plus learned watermark policy runs end to end, the detector separates protected from unprotected artifacts, and generated code retains non-trivial functional correctness.
- Current HumanEval scores are base `pass_at_1 = 41.67`; CodeTracer `pass_at_1 = 37.50`, `auroc = 91.67`, and `tpr_at_60_fpr = 100.00`.
- Added MBPP data loading and runner integration for a follow-up expansion job; not claiming `core_claim_plus` until that job completes and scores validate.

### [2026-06-11 10:06] - core_claim
- Continuation audit restored `core_claim`: the code implements CodeTracer's learned switch plus green-list logit biasing, artifact-only z-score detection, SFT proxy initialization, and GRPO-style reward optimization rather than a surrogate.
- Hardened `eval/` to recompute Pass@1 from saved completions and benchmark tests instead of trusting method-authored `passed` fields.
- Re-running `bash scripts/evaluate.sh && python validate.py --compare` kept the HumanEval scores unchanged.

### [2026-06-11 10:11] - method_runs
- Continued audit found the RL replay used a hard top-k green mask, so reward optimization did not provide a faithful gradient path for CodeTracer's token-set selection.
- Added a straight-through Gumbel top-k relaxation for RL training and changed the default job script to run SFT plus RL from a regenerated checkpoint.
- Milestone is reset to `method_runs` until the submitted fixed job revalidates the detection/functionality tradeoff.

### [2026-06-11 10:27] - core_claim
- Job `319967b0-972` completed the corrected SFT plus straight-through Gumbel top-k RL path and regenerated HumanEval/MBPP artifacts.
- Restored `core_claim` on the scaled HumanEval setting: base `pass_at_1 = 41.67`; CodeTracer `pass_at_1 = 37.50`, `auroc = 61.46`, and `tpr_at_60_fpr = 62.50`.
- Did not claim `core_claim_plus`: MBPP artifacts were generated and detected above random, but both base and CodeTracer had `pass_at_1 = 0.0`, so MBPP is not yet a useful functionality-preservation test.

### [2026-06-11 10:46] - core_claim_plus
- Job `5df71067-67b` completed the MBPP prompt-fix retest and validated scores for both HumanEval and MBPP.
- Advanced to `core_claim_plus`: HumanEval remains non-trivial with base `pass_at_1 = 41.67`, CodeTracer `pass_at_1 = 37.50`, `auroc = 60.59`, and `tpr_at_60_fpr = 62.50`; MBPP now has base and CodeTracer `pass_at_1 = 12.50`, CodeTracer `auroc = 56.68`, and `tpr_at_60_fpr = 62.50`.
- Added a reward-ablation job path for the next submission; `secondary_claims` is not claimed until ablation artifacts finish and validate.

### [2026-06-11 11:18] - core_claim_plus
- Job `e7b77573-82b` completed the full scaled pipeline plus reward ablations without runtime errors.
- HumanEval and MBPP core scores remain validated, preserving `core_claim_plus`.
- The 16-task reward-ablation run was inconclusive: full CodeTracer `auroc = 58.59`, without process advantage `auroc = 58.98`, and without outcome advantage `auroc = 58.59`; `secondary_claims` is therefore not claimed.
- Fixed the ablation scoring schema so the unwatermarked base artifacts are used as the detector negative class but not reported as a paper ablation method.

### [2026-06-11 11:44] - core_claim_plus
- Job `e815bc71-93d` completed the shared-SFT, larger-budget reward ablation and passed `python validate.py --compare`.
- The ablation now partially supports the process-reward contribution: full CodeTracer `pass_at_1 = 37.50`, `auroc = 61.11`, `tpr_at_60_fpr = 66.67`; without process advantage `pass_at_1 = 37.50`, `auroc = 58.68`, `tpr_at_60_fpr = 62.50`.
- The without-outcome-advantage variant remained identical to full CodeTracer on the scored slice, so `secondary_claims` is still not claimed. A follow-up job increases GRPO group size to test the outcome-advantage signal directly.

### [2026-06-11 12:13] - core_claim_plus
- Job `c9c93a34-e26` completed the GRPO group-size-4 reward ablation and passed `python validate.py --compare`.
- The final ablation scores are full CodeTracer `pass_at_1 = 37.50`, `auroc = 61.11`, `tpr_at_60_fpr = 66.67`; without process advantage `pass_at_1 = 37.50`, `auroc = 60.24`, `tpr_at_60_fpr = 62.50`; without outcome advantage `pass_at_1 = 37.50`, `auroc = 61.89`, `tpr_at_60_fpr = 58.33`.
- This run supports the TPR-side reward-ablation trend but not the paper's AUROC-primary ordering, so the final milestone remains `core_claim_plus`.

### [2026-06-11 13:40] - core_claim_plus
- Final audit confirmed the workspace still implements the paper's actual CodeTracer computation: learned switch decisions, learned green-list token selection, selective logit biasing, artifact-only z-score detection, SFT initialization, and GRPO-style reward optimization.
- `python validate.py --compare` passes, including scoring schema checks, import separation checks, artifact-based evaluation checks, and train/test evaluation checks.
- No further GPU submission is warranted within the remaining scope because the packaged environment is already validated at `core_claim_plus`, while the unresolved ablation gap is documented as a limitation rather than claimed as `secondary_claims`.

### [2026-06-11 13:44] - core_claim_plus
- Final verification re-ran `python validate.py --compare`; all checks passed.
- Verified the HumanEval, MBPP, and Qwen2.5-1.5B-Instruct download endpoints used by `scripts/download.sh` resolve successfully.
- Kept the milestone at `core_claim_plus`; the reduced-scale gym is usable, while the documented ablation limitation prevents a higher milestone.

## Stop Justification
- Completed at milestone `core_claim_plus`.
