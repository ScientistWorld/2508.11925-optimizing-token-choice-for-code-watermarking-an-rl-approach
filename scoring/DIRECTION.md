# Research Direction

## Research Problem
This benchmark studies attribution of generated code under functional constraints. The goal is to make protected code statistically identifiable without making the code fail tests or requiring privileged generation context during detection.

## Core Contribution
Work should remain in adaptive in-generation attribution for code. Improvements should make generated code easier to identify after release while preserving program behavior and avoiding privileged detector inputs.

## Approach Scope
Methods may change the protection mechanism, training process, detector calibration, or generation-time decision rules. They must still produce protected code during autoregressive generation and a detector that scores released code artifacts.

## Out of Bounds
- Replacing watermarking with post-hoc classification of code authorship.
- Using execution success, benchmark labels, prompts, or base-model logits as detector inputs at scoring time.
- Improving scores mainly by switching to a larger generator or by changing the scored benchmark.
- Hardcoding benchmark-specific token patterns or task IDs into the detector.
