# Overview

- **Paper ID:** 2508.11925
- **Title:** Optimizing Token Choice for Code Watermarking: An RL Approach
- **Domain:** Code generation / LLM watermarking
- **TL;DR:** CodeTracer learns a small policy that selectively biases code-generation tokens, so that a watermark can be detected from the released code alone while the program stays correct.

## Short Summary

The paper addresses attribution of LLM-generated code, where ordinary text watermarking can break syntax or functionality. CodeTracer pairs a frozen code LLM with a trainable watermark policy that decides whether to watermark each position and which token subset to favour. The policy is trained with execution and watermark rewards, so that generated code stays useful while its token statistics become detectable.

## Key Results (paper, OpenCoder-1.5B-Instruct)

- **HumanEval:** CodeTracer reports 62.65% Pass@1 and 77.71% AUROC. The unprotected generator gets 65.42% Pass@1. The baselines are WLLM (58.05% / 70.17%), EXP-edit (59.29% / 66.50%) and SWEET (60.46% / 76.24%).
- **MBPP:** CodeTracer reports 42.10% Pass@1 and 78.42% AUROC; the unprotected generator gets 43.35% Pass@1.
- **Variable renaming:** detection after renaming stays at 73.36% AUROC.
- **Reward ablation:** removing either the outcome or the process reward lowers the trade-off.

## This Gym

- **Generator.**
  - The gym uses Qwen2.5-Coder-1.5B-Instruct, frozen, with its weights pinned by hash.
  - OpenCoder-1.5B-Instruct, the paper's generator, is replaced by a 1.5B code-instruct model of the same size class.
- **What a method submits.** A method submits one watermark-policy file. The hidden test generates the protected code itself on held-out HumanEval and MBPP prompts, executes it, and detects the watermark from the code alone.
- **Details.** `evaluation.md` gives the protocol. `scoring/` gives the targets and rules.
