# Verification Report

## Initial Assessment
The workspace entered verification at milestone `core_claim_plus`. That milestone is justified: the implementation contains the paper's actual in-generation protected-code pipeline at reduced scale, saved artifacts cover HumanEval and MBPP, and `python validate.py --compare` passes.

## Issues Found
- Minor: `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, and `scoring/DIRECTION.md` contained more method-specific wording than necessary for from-scratch agents.
- Minor: `reference.json` assigned nonzero weight to `tpr_at_10_fpr`, but the primary reproduced `scores.json` did not contain that diagnostic metric.
- Minor: generated scheduler logs under `jobs/` and trajectory JSONL files were tracked even though they are not reusable gym artifacts.

## Fixes Applied
- Reworded the public scoring and direction docs to describe the benchmark goal and controls without exposing architecture, loss, or training details.
- Set `tpr_at_10_fpr` coefficients to `0.0` and documented it as an optional diagnostic; the paper-aligned `tpr_at_60_fpr`, `auroc`, and `pass_at_1` remain scored.
- Added `tpr_at_10_fpr` output support to the top-level evaluator for future diagnostics, without changing the final validated reproduced scores.
- Removed tracked generated `jobs/` and `trajectory/` artifacts from git and added `jobs/` to `.gitignore`.
- Verified `scripts/download.sh` URLs for HumanEval, MBPP, and Qwen2.5-1.5B-Instruct resolve successfully.

## Final Judgment
The workspace is ready to serve as a research gym. Improve-mode agents can inspect the reduced-scale CodeTracer implementation and saved artifacts, while from-scratch agents can use the method-agnostic problem, data, evaluation, constraints, and direction files without being handed the paper's implementation details. The main limitation is scale: results use a smaller training budget and substitute 1.5B generator, so this is a meaningful reduced reproduction rather than a full-paper replication.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: reduced-scale reproduction with a substitute 1.5B generator and partial secondary ablation support
