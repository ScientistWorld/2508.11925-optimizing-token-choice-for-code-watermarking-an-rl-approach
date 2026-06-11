#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: ~3.3 GB
# Estimated disk usage after extraction: ~3.3 GB
#
# Downloads are written to workspace-local paths so a fresh clone can
# reproduce the environment without machine-specific caches.

set -euo pipefail

cd /home/user

mkdir -p data/downloads

[ -e data/downloads/HumanEval.jsonl.gz ] || \
  curl -L https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz \
    -o data/downloads/HumanEval.jsonl.gz

[ -e data/downloads/sanitized-mbpp.json ] || \
  curl -L https://raw.githubusercontent.com/google-research/google-research/master/mbpp/sanitized-mbpp.json \
    -o data/downloads/sanitized-mbpp.json

[ -e data/downloads/Qwen2.5-1.5B-Instruct ] || \
  huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
    --local-dir data/downloads/Qwen2.5-1.5B-Instruct \
    --local-dir-use-symlinks False
