# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-05 08:05] - none
- Just started reproduction work.
- Read the paper and identified CodeTracer's generation, detection, training, and evaluation components.

### [2026-06-05 08:20] - none
- Implemented the initial scaled reproduction environment and prepared the first compute-node smoke job.

### [2026-06-05 08:29] - none
- First GPU smoke job built the container, trained the initial watermark policy, generated unwatermarked HumanEval baseline artifacts, and validated the baseline score path.
- The job was killed by cluster orphaning before RL training and CodeTracer watermarked generation completed, so no milestone above `none` is claimed.
- Fixed the evaluator schema and adjusted scripts to reuse existing artifacts before submitting a continuation job.

### [2026-06-05 08:33] - none
- Continuation job reused the baseline artifacts but failed in CodeTracer generation during RL because the model output embedding vocabulary is larger than the tokenizer/policy vocabulary.
- Patched generation, RL replay, and detection to align policy green masks to the model logit dimension while leaving padded model-only tokens ungreen.

### [2026-06-05 08:39] - method_runs
- Job `520d3727-438` completed one RL step, generated CodeTracer watermarked HumanEval outputs, and wrote artifact-based scores without errors.
- Minimal scores showed strong detectability (`codetracer auroc = 91.67`, `tpr_at_60_fpr = 100.0`) but zero functionality because generated function bodies had been dedented before execution.
- Fixed HumanEval completion trimming to preserve indentation and prepared a forced regeneration run before assessing `core_claim`.

### [2026-06-05 08:45] - core_claim
- Job `f62f760f-ffd` regenerated 12 HumanEval tasks with corrected indentation and completed baseline plus CodeTracer evaluation.
- Reproduced the central tradeoff on a scaled setup: CodeTracer code remained detectable (`auroc = 92.01`, `tpr_at_60_fpr = 100.0`) while retaining non-trivial execution correctness (`pass_at_1 = 25.0` vs. base `41.67`).
- Prepared a 24-task fixed-policy expansion run to test whether the result holds beyond the minimum subset.

## Stop Justification
- Not stopped. Core claim is reached on the minimum subset; a broader fixed-policy HumanEval run is being submitted.
