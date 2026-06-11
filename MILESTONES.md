# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-11 10:02] - core_claim
- Verified the scaled CodeTracer pipeline on HumanEval: the frozen LLM plus learned watermark policy runs end to end, the detector separates protected from unprotected artifacts, and generated code retains non-trivial functional correctness.
- Current HumanEval scores are base `pass_at_1 = 41.67`; CodeTracer `pass_at_1 = 37.50`, `auroc = 91.67`, and `tpr_at_60_fpr = 100.00`.
- Added MBPP data loading and runner integration for a follow-up expansion job; not claiming `core_claim_plus` until that job completes and scores validate.

### [2026-06-11 10:06] - core_claim
- Continuation audit restored `core_claim`: the code implements CodeTracer's learned switch plus green-list logit biasing, artifact-only z-score detection, SFT proxy initialization, and GRPO-style reward optimization rather than a surrogate.
- Hardened `eval/` to recompute Pass@1 from saved completions and benchmark tests instead of trusting method-authored `passed` fields.
- Re-running `bash scripts/evaluate.sh && python validate.py --compare` kept the HumanEval scores unchanged.

## Stop Justification
- Active reproduction remains in progress; no stop signal has been issued.
