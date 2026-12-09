"""Paper baselines expressed as policies of the gym's family (no training).

  wllm          WLLM (Kirchenbauer et al. 2023): keyed pseudo-random green list
                from the previous token, gamma = 0.5, delta = 2, every position.
  sweet_ctx     SWEET as the paper adapts it to a fixed context window: the switch
                is the SFT policy's learned entropy switch, the green list is keyed
                pseudo-random (re-initialised green head).
  no_watermark  switch always off (the unprotected generator).

Usage: python -m baseline.make_baselines --sft checkpoints/_work/sft/policy.pt --out-dir checkpoints/_baselines
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from method.policy import PolicyConfig, WatermarkPolicy, load_policy, save_policy


def keyed_random(context_size: int, seed: int, switch_bias: float) -> WatermarkPolicy:
    torch.manual_seed(seed)
    policy = WatermarkPolicy(PolicyConfig(context_size=context_size, d_model=128, n_layers=1, n_heads=4, ff_dim=256,
                                          green_rule="topk"))
    with torch.no_grad():
        policy.head.weight[0].zero_()
        policy.head.bias[0] = switch_bias
    return policy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True)
    ap.add_argument("--out-dir", default="checkpoints/_baselines")
    args = ap.parse_args()
    out = Path(args.out_dir)
    save_policy(out / "wllm" / "policy.pt", keyed_random(1, 15485863, 10.0))
    save_policy(out / "no_watermark" / "policy.pt", keyed_random(1, 15485863, -10.0))
    sweet = load_policy(args.sft)
    torch.manual_seed(32452843)
    fresh = torch.nn.Linear(sweet.cfg.d_model, sweet.cfg.vocab_size + 1)
    with torch.no_grad():
        sweet.head.weight[1:] = fresh.weight[1:]
        sweet.head.bias[1:] = fresh.bias[1:]
    sweet.cfg.green_rule = "topk"
    save_policy(out / "sweet_ctx" / "policy.pt", sweet)
    print("wrote baselines to", out)


if __name__ == "__main__":
    main()
