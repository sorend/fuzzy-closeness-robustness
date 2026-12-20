"""Ranking stability and evaluation metrics (Top-k Jaccard, RBO, Kendall tau, precision@k)."""

from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score


def ranking_order(
    scores: np.ndarray,
    tie_break: str = "index",
    rng: np.random.Generator | None = None,
    tie_tol: float = 1e-12,
) -> np.ndarray:
    """Descending ranking order of node indices under an explicit tie policy.

    - ``tie_break="index"`` (default, used for all reported benchmark numbers): stable
      descending sort of the raw float scores; exactly equal scores keep ascending node-index
      order. Because the same index order is used for the clean and perturbed rankings, tied
      blocks are resolved identically in both, which can inflate agreement for tie-heavy scores.
    - ``tie_break="random"``: scores are first quantised relative to max|score| at resolution
      ``tie_tol`` (so values equal up to floating-point noise count as tied) and ties are broken by
      an independent uniformly random permutation drawn from ``rng``. Calling this separately for
      the clean and perturbed scores removes any node-ID coupling between the two rankings.
    """
    s = np.asarray(scores, dtype=np.float64)
    if tie_break == "index":
        return np.argsort(-s, kind="mergesort")
    if tie_break == "random":
        if rng is None:
            rng = np.random.default_rng()
        scale = float(np.max(np.abs(s))) if s.size else 0.0
        q = np.round(s / scale / tie_tol) if scale > 0.0 else np.zeros_like(s)
        key = rng.permutation(s.size)
        return np.lexsort((key, -q))
    raise ValueError(f"Unknown tie_break policy: {tie_break!r}")


def topk_set(
    scores: np.ndarray,
    k: int,
    tie_tol: float = 1e-12,
    tie_break: str = "index",
    rng: np.random.Generator | None = None,
) -> set[int]:
    """Return exactly k top node indices (ties crossing position k are cut by ``tie_break``).

    Default ``tie_break="index"``: stable descending sort, exact ties resolved by ascending node
    index (no rounding). See :func:`ranking_order` for the random policy.
    """
    s = np.asarray(scores, dtype=np.float64)
    k = max(1, min(int(k), s.size))
    order = ranking_order(s, tie_break=tie_break, rng=rng, tie_tol=tie_tol)
    return set(order[:k].tolist())


def ties_cross_k(scores: np.ndarray, k: int, tie_tol: float = 1e-12) -> bool:
    """True if the k-th and (k+1)-th largest scores are tied (top-k set is then not unique)."""
    s = np.sort(np.asarray(scores, dtype=np.float64))[::-1]
    if k <= 0 or k >= s.size:
        return False
    scale = max(float(np.max(np.abs(s))), 1e-300)
    return bool(abs(s[k - 1] - s[k]) <= tie_tol * scale)


def topk_jaccard(
    clean_scores: np.ndarray,
    pert_scores: np.ndarray,
    k_frac: float = 0.05,
    k: int | None = None,
    tie_break: str = "index",
    rng: np.random.Generator | None = None,
) -> float:
    """Jaccard similarity between the top-k node sets of clean and perturbed rankings.

    k = max(5, round(k_frac * n)) unless given. Both sets have exactly k elements; ties crossing
    position k are resolved by ``tie_break`` (default: node index, identically in both rankings).
    """
    n = clean_scores.size
    if k is None:
        k = max(5, int(round(k_frac * n)))
    k = min(k, n)
    s1 = topk_set(clean_scores, k, tie_break=tie_break, rng=rng)
    s2 = topk_set(pert_scores, k, tie_break=tie_break, rng=rng)
    union = len(s1 | s2)
    return len(s1 & s2) / union if union > 0 else 1.0


def rbo(
    clean_scores: np.ndarray,
    pert_scores: np.ndarray,
    p: float = 0.95,
    max_depth: int | None = None,
    tie_break: str = "index",
    rng: np.random.Generator | None = None,
) -> float:
    """Rank-Biased Overlap (Webber, Moffat & Zobel 2010), extrapolated version.

    Top-weighted similarity in [0, 1] without an arbitrary hard cutoff.
    Higher p puts more weight deeper in the list; p=0.95 gives ~86% weight to top-40.
    Computed on two strict rankings (full depth n by default); ties are linearised by
    ``tie_break`` (default: node index), not handled by the tie-aware RBO variant.
    """
    n = clean_scores.size
    if n == 0:
        return 1.0
    if not (0.0 < p < 1.0):
        raise ValueError(f"RBO persistence p must be in (0, 1), got {p}")

    o1 = ranking_order(clean_scores, tie_break=tie_break, rng=rng)
    o2 = ranking_order(pert_scores, tie_break=tie_break, rng=rng)
    depth = n if max_depth is None else min(n, int(max_depth))

    s1: set[int] = set()
    s2: set[int] = set()
    overlap = 0
    weighted_sum = 0.0
    p_pow = 1.0  # p^(d-1)

    for d in range(1, depth + 1):
        a = int(o1[d - 1])
        b = int(o2[d - 1])
        if a == b:
            overlap += 1
        else:
            if a in s2:
                overlap += 1
            if b in s1:
                overlap += 1
        s1.add(a)
        s2.add(b)
        agreement_d = overlap / d
        weighted_sum += agreement_d * p_pow
        p_pow *= p

    # Extrapolated RBO_EXT: (1 - p) * sum_{d=1}^k A_d p^{d-1} + A_k * p^k
    return float((1.0 - p) * weighted_sum + (overlap / depth) * p_pow)


def kendall_tau(clean_scores: np.ndarray, pert_scores: np.ndarray) -> float:
    """Kendall's tau-b correlation between two score vectors (scipy ``kendalltau``, variant 'b';
    tied pairs enter the tau-b denominator correction; returns 0.0 if undefined, e.g. constant scores)."""
    tau, _ = kendalltau(clean_scores, pert_scores)
    return 0.0 if np.isnan(tau) else float(tau)


def spearman_rho(clean_scores: np.ndarray, pert_scores: np.ndarray) -> float:
    """Spearman's rank correlation between two score vectors."""
    if np.ptp(clean_scores) == 0.0 or np.ptp(pert_scores) == 0.0:
        return 0.0
    rho, _ = spearmanr(clean_scores, pert_scores)
    return 0.0 if np.isnan(rho) else float(rho)


def unique_value_ratio(scores: np.ndarray, decimals: int = 9) -> float:
    """Fraction of distinct values in scores (detects heavy tie degeneracy like step quantifiers)."""
    if scores.size == 0:
        return 0.0
    return float(np.unique(np.round(scores, decimals)).size) / float(scores.size)


def precision_at_k(scores: np.ndarray, binary_labels: np.ndarray, k: int) -> float:
    """Precision@k for ranking positive binary labels (e.g. essential genes)."""
    labels = np.asarray(binary_labels, dtype=np.float64)
    k = max(1, min(int(k), labels.size))
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")
    return float(np.mean(labels[order[:k]]))


def average_precision(scores: np.ndarray, binary_labels: np.ndarray) -> float:
    """Area under precision-recall curve (Average Precision)."""
    return float(average_precision_score(binary_labels, scores))


def auroc(scores: np.ndarray, binary_labels: np.ndarray) -> float:
    """Area under ROC curve."""
    return float(roc_auc_score(binary_labels, scores))
