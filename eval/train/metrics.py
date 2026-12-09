"""Detection metrics computed from detector scores (owned by this eval slice)."""
from __future__ import annotations

import math

TARGET_FPR = 0.05


def auroc(pos: list[float], neg: list[float]) -> float:
    """Mann-Whitney AUROC in percent; ties count one half."""
    if not pos or not neg:
        return 0.0
    scores = [(s, 1) for s in pos] + [(s, 0) for s in neg]
    scores.sort(key=lambda x: x[0])
    rank_sum = 0.0
    i = 0
    while i < len(scores):
        j = i
        while j < len(scores) and scores[j][0] == scores[i][0]:
            j += 1
        avg = (i + 1 + j) / 2.0
        rank_sum += avg * sum(1 for k in range(i, j) if scores[k][1] == 1)
        i = j
    n_pos, n_neg = len(pos), len(neg)
    return 100.0 * (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def tpr_at_fpr(pos: list[float], neg: list[float], fpr: float = TARGET_FPR) -> float:
    """True-positive rate (percent) at the strictest threshold whose FPR <= fpr.

    The threshold is the (floor(fpr*n)+1)-th largest negative score and a positive
    counts only if it is strictly above it, so ties go against the detector.
    """
    if not pos or not neg:
        return 0.0
    neg_sorted = sorted(neg, reverse=True)
    allowed = int(math.floor(fpr * len(neg_sorted) + 1e-9))
    threshold = neg_sorted[allowed] if allowed < len(neg_sorted) else -math.inf
    return 100.0 * sum(1 for s in pos if s > threshold) / len(pos)
