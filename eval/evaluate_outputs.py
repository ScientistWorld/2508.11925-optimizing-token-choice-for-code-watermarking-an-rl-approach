from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def tpr_at_fpr(labels, scores, target_fpr=0.60):
    fpr, tpr, _ = roc_curve(labels, scores)
    valid = tpr[fpr <= target_fpr]
    return float(valid.max()) if len(valid) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", default=["checkpoints/base_humaneval.jsonl", "checkpoints/codetracer_humaneval.jsonl"])
    ap.add_argument("--out", default="scoring/scores.json")
    args = ap.parse_args()

    rows = []
    for item in args.inputs:
        path = Path(item)
        if path.exists():
            rows.extend(read_jsonl(path))
    if not rows:
        raise SystemExit("No output artifacts found to evaluate.")

    results = {}
    by_method = {}
    for row in rows:
        by_method.setdefault(row["method"], []).append(row)
    for method, group in by_method.items():
        results[method] = {
            "pass_at_1": 100.0 * sum(bool(r["passed"]) for r in group) / len(group),
            "mean_z_score": float(np.mean([r.get("z_score", 0.0) for r in group])),
            "mean_green_fraction": float(np.mean([r.get("green_fraction", 0.0) for r in group])),
            "n_samples": len(group),
        }

    labels = [int(r["label"]) for r in rows]
    scores = [float(r.get("z_score", 0.0)) for r in rows]
    if len(set(labels)) == 2:
        detection = {
            "auroc": 100.0 * float(roc_auc_score(labels, scores)),
            "tpr_at_60_fpr": 100.0 * tpr_at_fpr(labels, scores, 0.60),
        }
        for method in results:
            results[method].update(detection)

    payload = {"experiments": {"humaneval_core": {"results": results}}}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
