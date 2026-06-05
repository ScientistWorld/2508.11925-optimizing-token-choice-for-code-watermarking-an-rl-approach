# Research Direction

## Research Problem
This benchmark studies attribution of generated code under functional constraints. The goal is to make protected code statistically identifiable without making the code fail tests or requiring privileged generation context during detection.

## Core Contribution
Work should remain in adaptive in-generation watermarking for code. Improvements should concern how a lightweight watermarking component decides where and how to bias token choices while preserving program behavior.

## Approach Scope
Methods may redesign the watermark policy architecture, discrete token-selection relaxation, reward formulation, training schedule, or selective application rule. They must still produce protected code during autoregressive generation and a detector that scores released code artifacts.

## Out of Bounds
- Replacing watermarking with post-hoc classification of code authorship.
- Using execution success, benchmark labels, prompts, or base-model logits as detector inputs at scoring time.
- Improving scores mainly by switching to a larger generator or by changing the scored benchmark.
- Hardcoding benchmark-specific token patterns or task IDs into the detector.
