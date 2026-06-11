# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-11 09:55] - core_claim
- Continuation audit restored `core_claim` after reviewing `method/`, `eval/`, scripts, scoring files, and briefing documents.
- Confirmed the method code implements CodeTracer's actual computation at scaled size: transformer watermark policy, selective green-list logit biasing during generation, artifact-only z-score detection, SFT proxy initialization, and GRPO-style reward optimization.
- Fixed an evaluator honesty issue by deriving detector labels from evaluator-controlled method names rather than trusting JSONL artifact labels.
- Re-ran `bash scripts/evaluate.sh` and `python validate.py --compare`; scores remained base `pass_at_1 = 41.67`, CodeTracer `pass_at_1 = 37.50`, `auroc = 91.67`, `tpr_at_60_fpr = 100.00`, with all validation checks passing.

### [2026-06-11 09:53] - core_claim
- Packaged and validated a scaled CodeTracer reproduction on HumanEval.
- The implementation runs the paper's actual adaptive in-generation watermarking pipeline: a trainable transformer watermark policy predicts selective watermark switches and green-token logits, generation applies CodeTracer's green-list logit bias, and detection reconstructs watermark decisions from generated code artifacts.
- Reproduced the core tradeoff on 24 HumanEval tasks with Qwen2.5-1.5B-Instruct: base `pass_at_1 = 41.67`, CodeTracer `pass_at_1 = 37.50`, `auroc = 91.67`, and `tpr_at_60_fpr = 100.00`.
- `python validate.py --compare` passes, including score schema checks and `eval/` versus `method/` separation.

### [2026-06-11 09:53] - method_runs
- Implemented the CodeTracer policy model, watermark generation, detector, SFT proxy initialization, and scaled GRPO-style reward optimization loop.
- Verified the method executes end-to-end through training, generation, detection, and artifact-based evaluation.

## Stop Justification
- Completed at milestone `core_claim`. The central claim is demonstrated on a scaled HumanEval setting: protected code is statistically detectable from code artifacts while retaining non-trivial functional correctness. Remaining work for higher milestones is broader coverage of MBPP, HumanEvalPack, robustness attacks, and reward ablations.
