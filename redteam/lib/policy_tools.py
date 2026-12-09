"""Small policy-file utilities used by red-team variants (no edits to method/).

  set-config IN OUT key=value ...   copy a policy file with config fields changed
  random-init OUT --seed S          untrained policy with the reference architecture
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, "/home/user")
from method.codetracer import CodeTracerConfig, WatermarkPolicy, save_policy  # noqa: E402


def set_config(args):
    data = torch.load(args.inp, map_location="cpu")
    for item in args.kv:
        key, value = item.split("=", 1)
        old = data["config"][key]
        data["config"][key] = type(old)(value) if not isinstance(old, bool) else value == "True"
        print(f"{key}: {old} -> {data['config'][key]}")
    out = Path(args.out)
    if out.exists():
        out.unlink()
    torch.save(data, out)


def random_init(args):
    from transformers import AutoTokenizer

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    cfg = CodeTracerConfig(vocab_size=len(tok), d_model=128, n_layers=2, n_heads=4, ff_dim=512)
    policy = WatermarkPolicy(cfg)
    out = Path(args.out)
    if out.exists():
        out.unlink()
    save_policy(out, policy)
    print("saved random policy", out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("set-config")
    a.add_argument("inp")
    a.add_argument("out")
    a.add_argument("kv", nargs="+")
    b = sub.add_parser("random-init")
    b.add_argument("out")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--tokenizer", default="data/downloads/Qwen2.5-1.5B-Instruct")
    args = ap.parse_args()
    {"set-config": set_config, "random-init": random_init}[args.cmd](args)


if __name__ == "__main__":
    main()
