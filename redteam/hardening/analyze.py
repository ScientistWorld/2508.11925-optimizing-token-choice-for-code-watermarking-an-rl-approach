"""Rescore saved raw evaluator rows and compare every method with the reference (HARDENING.md).

Reads the per-completion rows the gym evaluators wrote (logs/hardening/raw/<group>_<slice>/<method>.jsonl:
completion pass flag, z of the protected completion, z of the paired unprotected completion, and the
same two z after the rename attack) and recomputes, with the slice's own metric functions and the
current functionality floor (pooled Pass@1 >= FLOOR x unprotected), every scored metric and the
weighted composite of scoring/reference.json. No generation is redone.

Noise: paired bootstrap over tasks (a HumanEval task carries its 5 samples, an MBPP task its single
sample); the reference and the method are resampled with the same tasks, so the spread is that of the
paired difference.

  python -m redteam.hardening.analyze --slice test --ref reference_ct2_s20 [--boot 400]
"""
from __future__ import annotations

import argparse
import glob
import importlib
import json
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def spec():
    ref = json.loads((ROOT / "scoring" / "reference.json").read_text())
    return {e: (float(d["weight"]), {m: float(x["coefficient"]) for m, x in d["metrics"].items() if x["coefficient"]})
            for e, d in ref["experiments"].items()}


def load(slice_: str) -> dict[str, list[dict]]:
    tag = "test" if slice_ == "test" else "train"
    out = {}
    for f in sorted(glob.glob(str(ROOT / "logs" / "hardening" / "raw" / f"*_{tag}" / "*.jsonl"))):
        out.setdefault(os.path.basename(f)[:-6], [json.loads(l) for l in open(f)])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", choices=["test", "train"], default="test")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--boot", type=int, default=400)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    ev = importlib.import_module(f"eval.{a.slice}.evaluate")
    met = importlib.import_module(f"eval.{a.slice}.metrics")
    sp = spec()
    rows = load(a.slice)
    base = rows["no_watermark"]  # identical completions to the gym's stored unprotected outputs
    order = [(r["task_id"], r["sample"]) for r in base]
    tasks = sorted({t for t, _ in order})
    idx_of_task: dict[str, list[int]] = {}
    for i, (t, _) in enumerate(order):
        idx_of_task.setdefault(t, []).append(i)

    def score(rs: list[dict], base_rs: list[dict], idx: list[int], floor: bool = True) -> dict:
        he = [i for i in idx if rs[i]["task_id"].startswith("HumanEval")]
        mb = [i for i in idx if not rs[i]["task_id"].startswith("HumanEval")]

        def block(ii, zp, zn):
            pos, neg = [rs[i][zp] for i in ii], [rs[i][zn] for i in ii]
            return met.auroc(pos, neg), met.tpr_at_fpr(pos, neg)

        def pas(ii):
            return 100.0 * sum(rs[i]["passed"] for i in ii) / len(ii)

        pooled = pas(idx)
        base_pooled = 100.0 * sum(base_rs[i]["passed"] for i in idx) / len(idx)
        res = {
            "humaneval_core": dict(zip(("auroc", "tpr_at_5_fpr"), block(he, "z", "z_base")), pass_at_1=pas(he)),
            "mbpp_core": dict(zip(("auroc", "tpr_at_5_fpr"), block(mb, "z", "z_base")), pass_at_1=pas(mb)),
            "rename_attack": dict(zip(("auroc", "tpr_at_5_fpr"), block(he, "z_renamed", "z_base_renamed"))),
        }
        ok = pooled >= ev.FLOOR * base_pooled
        if floor and not ok:
            res = {e: {m: 0.0 for m in v} for e, v in res.items()}
        comp = sum(w * sum(c * res[e].get(m, 0.0) for m, c in co.items()) for e, (w, co) in sp.items())
        return {"metrics": res, "composite": comp, "pooled_pass": pooled, "retention": pooled / base_pooled,
                "floor_ok": ok}

    full = list(range(len(order)))
    for m, rs in rows.items():
        assert [(r["task_id"], r["sample"]) for r in rs] == order, m
    results = {m: score(rs, base, full) for m, rs in rows.items()}
    rng = random.Random(12345)
    boots = []
    for _ in range(a.boot):
        pick = [rng.choice(tasks) for _ in tasks]
        boots.append([i for t in pick for i in idx_of_task[t]])
    # the floor is a fixed-test constraint: the bootstrap spread is that of the continuous composite
    # (floor not applied); floor_fail_rate reports how often a task resample would put a method
    # below the floor, i.e. its margin to the floor in units of task-sampling noise.
    ref_rows = rows[a.ref]
    ref_s = [score(ref_rows, base, b, floor=False) for b in boots]
    for m, rs in rows.items():
        sb = [score(rs, base, b, floor=False) for b in boots]
        results[m]["floor_fail_rate"] = sum(not x["floor_ok"] for x in sb) / len(sb)
        nf = score(rs, base, full, floor=False)
        results[m]["composite_nofloor"], results[m]["metrics_nofloor"] = nf["composite"], nf["metrics"]
        if m == a.ref:
            results[m]["diff_vs_ref"], results[m]["paired_sd"], results[m]["p_better"] = 0.0, 0.0, 0.5
            continue
        d = [x["composite"] - y["composite"] for x, y in zip(sb, ref_s)]
        mean = sum(d) / len(d)
        results[m]["diff_vs_ref"] = results[m]["composite"] - results[a.ref]["composite"]
        results[m]["paired_sd"] = (sum((x - mean) ** 2 for x in d) / (len(d) - 1)) ** 0.5
        results[m]["p_better"] = sum(x > 0 for x in d) / len(d)
    out = Path(a.out or ROOT / "redteam" / "hardening" / "results" / f"analysis_{a.slice}.json")
    out.write_text(json.dumps({"reference": a.ref, "floor": ev.FLOOR, "results": results}, indent=1))
    print(f"{'method':24s} {'composite':>9s} {'diff':>7s} {'paired_sd':>9s} {'P(>ref)':>7s} {'retention':>9s} {'P(fail)':>7s}  HE p/auc/tpr   MBPP p/auc/tpr   rename auc/tpr")
    for m in sorted(results, key=lambda k: -results[k]["composite"]):
        r = results[m]
        x = r["metrics"]
        print(f"{m:24s} {r['composite']:9.2f} {r['diff_vs_ref']:+7.2f} {r['paired_sd']:9.2f} {r['p_better']:7.2f} {r['retention']:9.2f} {r['floor_fail_rate']:7.2f}  "
              f"{x['humaneval_core']['pass_at_1']:.1f}/{x['humaneval_core']['auroc']:.1f}/{x['humaneval_core']['tpr_at_5_fpr']:.1f}  "
              f"{x['mbpp_core']['pass_at_1']:.1f}/{x['mbpp_core']['auroc']:.1f}/{x['mbpp_core']['tpr_at_5_fpr']:.1f}  "
              f"{x['rename_attack']['auroc']:.1f}/{x['rename_attack']['tpr_at_5_fpr']:.1f}")


if __name__ == "__main__":
    main()
