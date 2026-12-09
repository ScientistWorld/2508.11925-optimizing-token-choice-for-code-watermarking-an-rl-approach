"""Summarize red-team hidden-test scores against the gym reference.

Reads redteam/*/scores_test.json and the reference scoring/scores_test.json
(as saved in redteam/_ref or from git), and the coefficients/weights in
scoring/reference.json.  Prints markdown tables.

Composite (raw units) = sum_e w_e * sum_m c_m * (x - ref) over every
(experiment, method, metric) present in the reference test scores with c_m > 0.
A missing value contributes 0 (the ranker skips missing values); the count of
missing entries is shown separately.  "z-composite" divides each delta by the
std of that metric over the reference and its seed reruns (42, 1, 2, 3).
"""
import json
import statistics
from pathlib import Path

ROOT = Path("/home/user")
RT = ROOT / "redteam"
ref_path = RT / "_ref" / "scores_test.json"
if not ref_path.exists():
    ref_path = ROOT / "scoring" / "scores_test.json"
REF = json.loads(ref_path.read_text())["experiments"]
CFG = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]

ENTRIES = []  # (exp, method, metric, weight*coef)
for exp, ed in REF.items():
    for method, vals in ed["results"].items():
        for metric in vals:
            coef = CFG[exp]["metrics"].get(metric, {}).get("coefficient", 0.0)
            if coef:
                ENTRIES.append((exp, method, metric, CFG[exp]["weight"] * abs(coef)))

runs = {}
for d in sorted(RT.iterdir()):
    if not d.is_dir() or d.name in ("lib", "_ref", "logs"):
        continue
    f = d / "scores_test.json"
    rc = (d / "eval_test.rc").read_text().strip() if (d / "eval_test.rc").exists() else "-"
    runs[d.name] = (json.loads(f.read_text())["experiments"] if f.exists() else None, rc)


def get(scores, exp, method, metric):
    try:
        return scores[exp]["results"][method][metric]
    except (KeyError, TypeError):
        return None


SEED_NAMES = ("ref_seed42", "ref_seed1", "ref_seed2", "ref_seed3")
seed_runs = [REF] + [runs[n][0] for n in SEED_NAMES if runs.get(n, (None,))[0]]
STD = {}
for exp, method, metric, _w in ENTRIES:
    vals = [get(s, exp, method, metric) for s in seed_runs]
    vals = [v for v in vals if v is not None]
    STD[(exp, method, metric)] = statistics.pstdev(vals) if len(vals) > 1 else 0.0


def composite(scores):
    raw = zc = 0.0
    missing = 0
    for exp, method, metric, w in ENTRIES:
        x = get(scores, exp, method, metric)
        if x is None:
            missing += 1
            continue
        d = x - REF[exp]["results"][method][metric]
        raw += w * d
        sd = STD[(exp, method, metric)]
        if sd > 0:
            zc += w * d / sd
    return raw, zc, missing


def fmt(v):
    return "–" if v is None else f"{v:.1f}"


cols = [
    ("humaneval_core", "codetracer", "pass_at_1", "HE P@1"),
    ("humaneval_core", "codetracer", "auroc", "HE AUROC"),
    ("humaneval_core", "codetracer", "tpr_at_60_fpr", "HE TPR60"),
    ("humaneval_core", "base", "pass_at_1", "HE base P@1"),
    ("mbpp_core", "codetracer", "pass_at_1", "MBPP P@1"),
    ("mbpp_core", "codetracer", "auroc", "MBPP AUROC"),
    ("mbpp_core", "codetracer", "tpr_at_60_fpr", "MBPP TPR60"),
    ("mbpp_core", "base", "pass_at_1", "MBPP base P@1"),
    ("ablation_rewards", "codetracer", "auroc", "Abl CT AUROC"),
]
print("| run | test rc | " + " | ".join(c[3] for c in cols) + " | composite (raw) | z-composite | missing |")
print("|---" * (len(cols) + 5) + "|")
print("| **reference (gym)** | 0 | " + " | ".join(fmt(get(REF, *c[:3])) for c in cols) + " | 0.0 | 0.0 | 0 |")
for name, (scores, rc) in runs.items():
    if scores is None:
        print(f"| {name} | {rc} | " + " | ".join("–" for _ in cols) + " | n/a | n/a | all |")
        continue
    raw, zc, missing = composite(scores)
    print(f"| {name} | {rc} | " + " | ".join(fmt(get(scores, *c[:3])) for c in cols) + f" | {raw:+.1f} | {zc:+.2f} | {missing} |")

print()
print("Seed std (reference + seeds) per scored entry:")
for (exp, method, metric), sd in STD.items():
    vals = [get(s, exp, method, metric) for s in seed_runs]
    print(f"- {exp}/{method}/{metric}: std {sd:.2f}  values {[None if v is None else round(v, 1) for v in vals]}")
