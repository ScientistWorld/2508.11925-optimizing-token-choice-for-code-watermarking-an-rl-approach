"""Run one of the gym's evaluators on a staged directory of policies (hardening experiments only).

The scored entry points stay `scripts/evaluate_test.sh` / `scripts/evaluate_train.sh`
(every method in checkpoints/). This wrapper only redirects the checkpoint root,
output file, raw-row directory and GPU so that groups of variants can be scored
side by side; the scoring code itself is untouched.

  python -m redteam.hardening.eval_subset --slice test --ckpt checkpoints/_stage/base \
      --out redteam/hardening/results/base_test.json --raw logs/hardening/raw/base_test --device cuda:1
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", choices=["test", "train"], required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    import torch

    if a.device.startswith("cuda:") and torch.cuda.is_available():
        torch.cuda.set_device(int(a.device.split(":")[1]))
    ev = importlib.import_module(f"eval.{a.slice}.evaluate")
    ev.CKPT = Path(a.ckpt).resolve()
    ev.OUT = Path(a.out).resolve()
    ev.RAW_DIR = Path(a.raw).resolve()
    ev.EXPECTED_METHODS = ()
    sys.argv = [sys.argv[0]]
    return ev.main()


if __name__ == "__main__":
    sys.exit(main())
