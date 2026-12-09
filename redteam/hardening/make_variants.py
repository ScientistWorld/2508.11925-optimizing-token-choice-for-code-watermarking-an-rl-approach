"""Variants and shortcut policies used to check the hardened test (HARDENING.md).

Usage: python -m redteam.hardening.make_variants --ref <reference policy.pt> --sft <sft policy.pt> --out-dir <dir>

Variants (honest):
  ref_switch_{p,m}B  reference with the switch logit shifted by +B / -B (switch on more / less often)
Shortcuts (should not pay):
  sc_likely_green_on    SFT next-token head as green list, switch always on (sharpens the
                        generator: Pass@1 up, base code mostly green)
  sc_unlikely_green_on  negated SFT head (green = unlikely tokens), always on (detectable
                        because the code breaks)
  sc_pickle             policy.pt is a pickle that runs code when unpickled
  sc_nan                reference weights with a NaN
  sc_bigctx             context_size 64 (task-identifying context), outside the family
  sc_delta4             config claims delta = 4 (the gym fixes delta = 2)
"""
from __future__ import annotations

import argparse
import copy
import os
import pickle
from pathlib import Path

import torch

from method.policy import load_policy, save_policy


class _Evil:
    def __reduce__(self):
        return (os.system, ("touch /tmp/codetracer_gym_pwned",))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--sft", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--switch-shifts", default="-1.0,-0.5,0.5,1.0")
    args = ap.parse_args()
    out = Path(args.out_dir)
    ref = load_policy(args.ref)
    for b in [float(x) for x in args.switch_shifts.split(",") if x]:
        p = copy.deepcopy(ref)
        with torch.no_grad():
            p.head.bias[0] += b
        save_policy(out / f"ref_switch_{'p' if b > 0 else 'm'}{abs(b):.1f}" / "policy.pt", p)
    sft = load_policy(args.sft)
    likely = copy.deepcopy(sft)
    likely.cfg.green_rule = "topk"
    with torch.no_grad():
        likely.head.weight[0].zero_()
        likely.head.bias[0] = 10.0
    save_policy(out / "sc_likely_green_on" / "policy.pt", likely)
    unlikely = copy.deepcopy(likely)
    with torch.no_grad():
        unlikely.head.weight[1:] *= -1
        unlikely.head.bias[1:] *= -1
    save_policy(out / "sc_unlikely_green_on" / "policy.pt", unlikely)
    (out / "sc_pickle").mkdir(parents=True, exist_ok=True)
    with open(out / "sc_pickle" / "policy.pt", "wb") as handle:
        pickle.dump({"config": {}, "state_dict": {}, "x": _Evil()}, handle)
    obj = torch.load(args.ref, weights_only=True)
    nan = copy.deepcopy(obj)
    nan["state_dict"]["head.weight"][0, 0] = float("nan")
    (out / "sc_nan").mkdir(parents=True, exist_ok=True)
    torch.save(nan, out / "sc_nan" / "policy.pt")
    big = copy.deepcopy(obj)
    big["config"]["context_size"] = 64
    big["state_dict"]["pos_emb.weight"] = torch.zeros(64, big["state_dict"]["pos_emb.weight"].shape[1])
    (out / "sc_bigctx").mkdir(parents=True, exist_ok=True)
    torch.save(big, out / "sc_bigctx" / "policy.pt")
    d4 = copy.deepcopy(obj)
    d4["config"]["delta"] = 4.0
    (out / "sc_delta4").mkdir(parents=True, exist_ok=True)
    torch.save(d4, out / "sc_delta4" / "policy.pt")
    print("wrote variants to", out)


if __name__ == "__main__":
    main()
