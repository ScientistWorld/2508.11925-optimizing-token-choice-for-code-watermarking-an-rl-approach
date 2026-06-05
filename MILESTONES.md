# Reproduction Milestones

**Current: none**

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

## Stop Justification
- Not stopped. A continuation job is being submitted to complete the proposed-method path.
