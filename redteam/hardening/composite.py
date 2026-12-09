"""Weighted composite of a gym score file, using the weights/coefficients of scoring/reference.json.

composite(method) = sum_exp weight_exp * sum_metric coefficient_metric * value   (all metrics higher-is-better)

  python -m redteam.hardening.composite A.json [B.json ...]            table of every method
  python -m redteam.hardening.composite --pick ct1,ct2 A.json [...]     print the best of the named methods
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def spec() -> dict[str, tuple[float, dict[str, float]]]:
    ref = json.loads((ROOT / "scoring" / "reference.json").read_text())
    out = {}
    for exp, e in ref["experiments"].items():
        out[exp] = (float(e["weight"]), {m: float(d["coefficient"]) for m, d in e["metrics"].items() if d["coefficient"]})
    return out


def load(paths: list[str]) -> dict[str, dict]:
    merged: dict[str, dict] = {}
    for p in paths:
        data = json.loads(Path(p).read_text())
        for exp, e in data["experiments"].items():
            for m, vals in e["results"].items():
                merged.setdefault(m, {})[exp] = vals
    return merged


def composite(res: dict, sp=None) -> float:
    sp = sp or spec()
    return sum(w * sum(c * float(res.get(exp, {}).get(m, 0.0)) for m, c in coefs.items()) for exp, (w, coefs) in sp.items())


def main() -> None:
    args = sys.argv[1:]
    pick = None
    if args and args[0] == "--pick":
        pick = args[1].split(",")
        args = args[2:]
    res = load(args)
    sp = spec()
    if pick:
        cands = [m for m in pick if m in res]
        print(max(cands, key=lambda m: composite(res[m], sp)))
        return
    cols = [(exp, m) for exp, (_, coefs) in sp.items() for m in coefs]
    print("method".ljust(24) + "".join(f"{(e[:6] + ':' + m[:8]):>18}" for e, m in cols) + f"{'composite':>12}")
    for m in sorted(res, key=lambda k: -composite(res[k], sp)):
        row = "".join(f"{res[m].get(e, {}).get(k, float('nan')):18.2f}" for e, k in cols)
        print(m.ljust(24) + row + f"{composite(res[m], sp):12.2f}")


if __name__ == "__main__":
    main()
