"""Tests for E1 additions: explicit tie policies in ranking metrics (backward compatible)."""

import numpy as np

from robust_qgc import ranking_order, rbo, ties_cross_k, topk_jaccard, topk_set


def test_index_tiebreak_is_default_and_unchanged():
    s = np.array([1.0, 3.0, 3.0, 2.0, 3.0])
    assert topk_set(s, 2) == {1, 2}
    assert list(ranking_order(s)) == [1, 2, 4, 3, 0]


def test_constant_scores_index_vs_random():
    n = 200
    c = np.zeros(n)
    # index tie-breaking makes a constant ranking look perfectly stable
    assert topk_jaccard(c, c) == 1.0
    assert abs(rbo(c, c) - 1.0) < 1e-9
    rng = np.random.default_rng(0)
    vals = [topk_jaccard(c, c, tie_break="random", rng=rng) for _ in range(50)]
    # expected Jaccard of two independent random 10-sets out of 200 is small
    assert np.mean(vals) < 0.15


def test_random_tiebreak_respects_strict_order():
    rng = np.random.default_rng(1)
    s = np.arange(50, dtype=float)
    assert topk_set(s, 5, tie_break="random", rng=rng) == {45, 46, 47, 48, 49}
    assert topk_jaccard(s, s + 1e-3, tie_break="random", rng=rng) == 1.0


def test_float_noise_counts_as_tie_for_random_policy():
    s = np.array([1.0, 1.0 + 1e-15, 0.5])
    rng = np.random.default_rng(2)
    firsts = {int(ranking_order(s, tie_break="random", rng=rng)[0]) for _ in range(40)}
    assert firsts == {0, 1}


def test_ties_cross_k():
    s = np.array([5.0, 4.0, 4.0, 1.0])
    assert ties_cross_k(s, 2)
    assert not ties_cross_k(s, 1)
    assert not ties_cross_k(s, 3)
