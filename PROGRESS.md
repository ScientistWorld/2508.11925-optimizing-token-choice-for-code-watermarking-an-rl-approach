# Progress

## What Works

- Paper analysis completed and briefing files drafted.
- Implemented a scaled CodeTracer reproduction: transformer watermark policy, selective green-list logit biasing, z-score detector, SFT proxy initialization, and a small reward optimization loop using execution and watermark rewards.
- Implemented artifact-based HumanEval evaluation; `eval/` reads JSONL outputs and does not import `method/`.

## Results

- No compute-node results yet. The first submitted job will smoke-test the full HumanEval loop and write `scoring/scores.json`.

## Remaining

- Run the submitted job, inspect `scores.json`, and iterate if detectability or functionality is broken.
- Expand beyond the minimal HumanEval smoke run toward larger HumanEval coverage, MBPP, and reward ablations if budget allows.

## Issues

- The anonymous code URL in the paper is inaccessible. A public GitHub repository with the same name was inspected but is for agent trajectory diagnosis, not this watermarking paper, so it was not used.

## Deviations from Paper

- Paper used OpenCoder-1.5B-Instruct; this workspace uses cached Qwen2.5-1.5B-Instruct for the first reproduction because OpenCoder weights were not present in shared storage and Qwen2.5 is a similar-scale open code-capable model already available offline for compute nodes.
- Paper used a 118M watermark policy and 500 training steps on one A100; the first smoke job uses a smaller policy and fewer steps to validate the actual pipeline before scaling.
