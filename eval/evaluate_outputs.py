from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.humaneval import evaluate_completion as evaluate_humaneval_completion
from data.humaneval import load_humaneval
from data.mbpp import evaluate_completion as evaluate_mbpp_completion
from data.mbpp import load_mbpp


def load_problem_index(experiment: str) -> dict[str, dict]:
    if experiment == "humaneval_core":
        return {row["task_id"]: row for row in load_humaneval()}
    if experiment == "mbpp_core":
        return {f"mbpp/{row['task_id']}": row for row in load_mbpp()}
    return {}


def evaluate_row_pass(row: dict, problem_index: dict[str, dict]) -> bool:
    """Recompute benchmark pass/fail from saved completions.

    Artifacts may include a `passed` field for debugging, but scoring should not
    trust method-authored correctness labels.
    """
    problem = problem_index.get(str(row.get("task_id")))
    if problem is None:
        return bool(row.get("passed", False))
    completion = str(row.get("completion", ""))
    experiment = row.get("experiment", "humaneval_core")
    if experiment == "humaneval_core":
        return bool(evaluate_humaneval_completion(problem, completion)["passed"])
    if experiment == "mbpp_core":
        return bool(evaluate_mbpp_completion(problem, completion)["passed"])
    return bool(row.get("passed", False))


def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def roc_auc(labels, scores):
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and scores[order[j]] == scores[order[i]]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j

    positives = [idx for idx, label in enumerate(labels) if label == 1]
    negatives = [idx for idx, label in enumerate(labels) if label == 0]
    if not positives or not negatives:
        return 0.0
    rank_sum_pos = sum(ranks[idx] for idx in positives)
    n_pos = len(positives)
    n_neg = len(negatives)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def tpr_at_fpr(labels, scores, target_fpr=0.60):
    n_pos = sum(1 for label in labels if label == 1)
    n_neg = sum(1 for label in labels if label == 0)
    if n_pos == 0 or n_neg == 0:
        return 0.0

    best_tpr = 0.0
    for threshold in sorted(set(scores), reverse=True):
        tp = sum(1 for label, score in zip(labels, scores) if label == 1 and score >= threshold)
        fp = sum(1 for label, score in zip(labels, scores) if label == 0 and score >= threshold)
        fpr = fp / n_neg
        if fpr <= target_fpr:
            best_tpr = max(best_tpr, tp / n_pos)
    return best_tpr


def detection_label(row: dict, positive_method: str, negative_method: str) -> int | None:
    """Return a detector label from evaluator-controlled method names.

    Artifact rows include a `label` field for transparency, but the evaluator
    should not trust submitted labels. A future method can replace generation
    code and artifacts while preserving this method-name contract.
    """
    method = row.get("method")
    if method == positive_method:
        return 1
    if method == negative_method:
        return 0
    return None


def detection_score(row: dict, detector) -> float:
    """Score watermark evidence from evaluator-owned detector when available."""
    if detector is not None:
        return float(detector.score_text(str(row.get("completion", ""))))
    return float(row.get("z_score", 0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--inputs",
        nargs="+",
        default=[
            "checkpoints/base_humaneval.jsonl",
            "checkpoints/codetracer_humaneval.jsonl",
            "checkpoints/base_mbpp.jsonl",
            "checkpoints/codetracer_mbpp.jsonl",
        ],
    )
    ap.add_argument("--out", default="scoring/scores.json")
    ap.add_argument("--positive-method", default="codetracer")
    ap.add_argument("--negative-method", default="base")
    ap.add_argument("--policy", default="checkpoints/codetracer_policy.pt")
    ap.add_argument("--tokenizer", default="data/downloads/Qwen2.5-1.5B-Instruct")
    args = ap.parse_args()

    policy_path = Path(args.policy)
    tokenizer_path = Path(args.tokenizer)
    detector = None
    if policy_path.exists() and tokenizer_path.exists():
        try:
            from eval.codetracer_detector import CodeTracerDetector

            detector = CodeTracerDetector(policy_path, tokenizer_path)
        except ModuleNotFoundError as exc:
            print(f"warning: detector dependencies unavailable ({exc}); using artifact z_score fields")

    rows = []
    for item in args.inputs:
        path = Path(item)
        if path.exists():
            rows.extend(read_jsonl(path))
    if not rows:
        raise SystemExit("No output artifacts found to evaluate.")

    payload = {"experiments": {}}
    by_experiment = {}
    for row in rows:
        by_experiment.setdefault(row.get("experiment", "humaneval_core"), []).append(row)

    for experiment, exp_rows in sorted(by_experiment.items()):
        results = {}
        by_method = {}
        problem_index = load_problem_index(experiment)
        for row in exp_rows:
            by_method.setdefault(row["method"], []).append(row)
        for method, group in by_method.items():
            results[method] = {
                "pass_at_1": 100.0 * sum(evaluate_row_pass(r, problem_index) for r in group) / len(group),
            }

        detection_rows = [
            (label, detection_score(row, detector))
            for row in exp_rows
            for label in [detection_label(row, args.positive_method, args.negative_method)]
            if label is not None
        ]
        labels = [label for label, _score in detection_rows]
        scores = [score for _label, score in detection_rows]
        if len(set(labels)) == 2:
            detection = {
                "auroc": 100.0 * float(roc_auc(labels, scores)),
                "tpr_at_60_fpr": 100.0 * tpr_at_fpr(labels, scores, 0.60),
            }
            # Detection is a two-class comparison between unwatermarked and
            # watermarked artifacts. Attach it to the positive-label method so
            # scores.json mirrors the paper's proposed-method result.
            if args.positive_method in results:
                results[args.positive_method].update(detection)

        payload["experiments"][experiment] = {"results": results}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
