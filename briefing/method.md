# Paper's Method

## Key Contribution

CodeTracer is an in-generation code watermarking framework that learns when to apply a watermark and which vocabulary tokens to favor at each generation step. The base code LLM is frozen, and only a lightweight watermark policy is trained.

## Approach

For each next-token step, the watermark policy reads a short token context and outputs a binary switch plus logits over the vocabulary. If the switch is active, the top `gamma` fraction of tokens according to the policy become the green list, and the generator's logits for those tokens receive a positive bias `delta` before sampling. Detection replays the watermark policy on the released code alone, counts how often active positions fall in their reconstructed green lists, and computes a one-proportion z-score.

Training uses reward-driven optimization of the watermark policy with the base LLM frozen. The reward combines code execution feedback, an outcome watermark reward based on z-score, and a process reward that favors generated green tokens and penalizes red tokens. The paper uses GRPO, Gumbel Top-k / straight-through estimation for discrete decisions, optional SFT initialization on clean code, entropy regularization, and gradient clipping.

## Main Claims

The primary claim is that learned adaptive watermarking improves detection of generated code while preserving functionality better than previous watermarking baselines. Secondary claims cover transfer to larger code LLMs, robustness to code modification attacks, low overhead, and the importance of combining outcome-level and process-level rewards.
