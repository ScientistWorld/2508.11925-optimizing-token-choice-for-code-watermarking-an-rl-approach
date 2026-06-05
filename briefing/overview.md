# Overview

- **Paper ID:** 2508.11925
- **Title:** Optimizing Token Choice for Code Watermarking: An RL Approach
- **Domain:** Code generation / LLM watermarking
- **TL;DR:** CodeTracer learns a small policy that selectively biases code-generation tokens to embed a detectable watermark while maintaining program correctness.

## Short Summary

The paper addresses attribution of LLM-generated code, where ordinary text watermarking can break syntax or functionality. CodeTracer combines a frozen code LLM with a trainable watermark policy that decides whether to watermark each position and which token subset to bias. The policy is trained with execution and watermark rewards so that generated code remains useful while its token statistics become detectable from the code alone.

## Key Results

- On HumanEval, CodeTracer reports 62.65% Pass@1 and 77.71% AUROC, outperforming active watermarking baselines on the detection/functionality tradeoff.
- On MBPP, CodeTracer reports 42.10% Pass@1 and 78.42% AUROC.
- The paper reports transfer to OpenCoder-8B with 71.77% Pass@1 and 78.69% AUROC after training the watermark policy on the 1.5B model.
