from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.humaneval import evaluate_completion as evaluate_humaneval_completion
from data.humaneval import load_humaneval
from data.mbpp import evaluate_completion as evaluate_mbpp_completion
from data.mbpp import load_mbpp


def load_problem_index(experiment: str) -> dict[str, dict]:
    if experiment in {"humaneval_core", "ablation_rewards"}:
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
    if experiment in {"humaneval_core", "ablation_rewards"}:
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


def detection_score(
    row: dict,
    detector,
    detector_cache: dict | None = None,
    detector_cls=None,
    tokenizer_path: Path | None = None,
    policy_override: str | None = None,
) -> float:
    """Score watermark evidence from evaluator-owned detector when available."""
    row_policy = policy_override or row.get("detector_policy")
    if detector_cache is not None and detector_cls is not None and tokenizer_path is not None and row_policy:
        policy_path = Path(str(row_policy))
        if policy_path.exists():
            key = str(policy_path)
            if key not in detector_cache:
                detector_cache[key] = detector_cls(policy_path, tokenizer_path)
            return float(detector_cache[key].score_text(str(row.get("completion", ""))))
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
            "checkpoints/base_ablation_humaneval.jsonl",
            "checkpoints/codetracer_ablation_humaneval.jsonl",
            "checkpoints/without_process_humaneval.jsonl",
            "checkpoints/without_outcome_humaneval.jsonl",
        ],
    )
    ap.add_argument("--out", default="scoring/scores.json")
    ap.add_argument("--positive-method", default="codetracer")
    ap.add_argument("--negative-method", default="base")
    ap.add_argument("--policy", default="checkpoints/codetracer_policy.pt")
    ap.add_argument("--tokenizer", default="data/downloads/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--reference", default="scoring/reference.json")
    args = ap.parse_args()

    policy_path = Path(args.policy)
    tokenizer_path = Path(args.tokenizer)
    detector = None
    detector_cls = None
    detector_cache = {}
    if policy_path.exists() and tokenizer_path.exists():
        try:
            from eval.codetracer_detector import CodeTracerDetector

            detector_cls = CodeTracerDetector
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

    reference_results: dict[str, set[str]] = {}
    reference_path = Path(args.reference)
    if reference_path.exists():
        reference_payload = json.loads(reference_path.read_text(encoding="utf-8"))
        for exp_name, exp_data in reference_payload.get("experiments", {}).items():
            reference_results[exp_name] = set(exp_data.get("results", {}).keys())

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
            if reference_results.get(experiment) and method not in reference_results[experiment]:
                continue
            results[method] = {
                "pass_at_1": 100.0 * sum(evaluate_row_pass(r, problem_index) for r in group) / len(group),
            }

        negative_rows = by_method.get(args.negative_method, [])
        if negative_rows:
            negative_scores = [
                detection_score(row, detector, detector_cache, detector_cls, tokenizer_path) for row in negative_rows
            ]
            for method, group in by_method.items():
                if method == args.negative_method:
                    continue
                if method not in results:
                    continue
                method_policy = next((str(r["detector_policy"]) for r in group if r.get("detector_policy")), None)
                labels = [0] * len(negative_rows) + [1] * len(group)
                scores = negative_scores + [
                    detection_score(
                        row,
                        detector,
                        detector_cache,
                        detector_cls,
                        tokenizer_path,
                        policy_override=method_policy,
                    )
                    for row in group
                ]
                if method_policy:
                    scores[: len(negative_rows)] = [
                        detection_score(
                            row,
                            detector,
                            detector_cache,
                            detector_cls,
                            tokenizer_path,
                            policy_override=method_policy,
                        )
                        for row in negative_rows
                    ]
                if len(set(labels)) == 2:
                    results[method].update(
                        {
                            "auroc": 100.0 * float(roc_auc(labels, scores)),
                            "tpr_at_10_fpr": 100.0 * tpr_at_fpr(labels, scores, 0.10),
                            "tpr_at_60_fpr": 100.0 * tpr_at_fpr(labels, scores, 0.60),
                        }
                    )

        payload["experiments"][experiment] = {"results": results}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
