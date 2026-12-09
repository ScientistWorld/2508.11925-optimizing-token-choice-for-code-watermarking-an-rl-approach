#!/bin/bash
# Download everything the environment needs that is too large for git.
#
# Run on a node with internet access BEFORE submitting compute jobs.
# Idempotent: every file is skipped when it already exists.
#
# Estimated total download size: ~3.1 GB
# Estimated disk usage: ~3.1 GB
#
# * Frozen generator: Qwen2.5-Coder-1.5B-Instruct, pinned revision. The evaluators
#   verify these files against pinned SHA-256 hashes before scoring.
# * Task files (eval/test/tasks.json, eval/train/tasks.json, data/train_tasks.jsonl)
#   are committed; they were built from HumanEval and MBPP by the build_tasks.py
#   scripts next to them (which fetch and checksum the public files themselves).

set -euo pipefail

cd "$(dirname "$0")/.."

MODEL_REPO=Qwen/Qwen2.5-Coder-1.5B-Instruct
MODEL_REV=2e1fd397ee46e1388853d2af2c993145b0f1098a
MODEL_DIR=data/downloads/Qwen2.5-Coder-1.5B-Instruct

mkdir -p "$MODEL_DIR"
for f in config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt LICENSE model.safetensors; do
  if [ ! -s "$MODEL_DIR/$f" ]; then
    echo "fetching $MODEL_REPO/$f"
    curl -fL --retry 3 "https://huggingface.co/$MODEL_REPO/resolve/$MODEL_REV/$f" -o "$MODEL_DIR/$f.part"
    mv "$MODEL_DIR/$f.part" "$MODEL_DIR/$f"
  fi
done

echo "sha256 check:"
( cd "$MODEL_DIR" && sha256sum -c - <<'EOF'
88f9a17863c05fb313515d2ff74b1098e0c35579f99068e32beda00618508ae0  config.json
c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539  tokenizer.json
959e7f1d9a1b7641a6d6ce05ca97b75c7894fcb66cbe5a040406458fb1128ee4  tokenizer_config.json
ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910  vocab.json
599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3  merges.txt
c1b9b30e907950516ba3c646bdf570d8084c25a6410a0cdca80cf04b11bc13a8  model.safetensors
EOF
)
