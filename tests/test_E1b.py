"""Tests for the E1b fixed-target / small-p analysis helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import igraph as ig
import numpy as np
from scipy.stats import kendalltau

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

from exp1b_fixed_target import _jaccard_random_ties, _topk_random_ties  # noqa: E402
from exp1b_fixed_target_analysis import holm  # noqa: E402
from exp1b_small_p_diagnostics import _tie_stats  # noqa: E402
from robust_qgc import PowerQuantifier, compute_reach_curves, decay_increments  # noqa: E402


def test_holm_matches_manual() -> None:
    p = np.array([0.01, 0.04, 0.03, 0.2])
    adj = holm(p)
    # sorted: 0.01*4=0.04, 0.03*3=0.09, 0.04*2=0.08->0.09 (monotone), 0.2*1=0.2
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.2])


def test_random_tie_topk_respects_strict_order() -> None:
    rng = np.random.default_rng(0)
    s = np.array([5.0, 4.0, 3.0, 3.0, 3.0, 1.0])
    for _ in range(20):
        top = _topk_random_ties(s, 3, rng)
        assert {0, 1} <= top and len(top) == 3 and top <= {0, 1, 2, 3, 4}
    # a constant score has no discriminative content: random tie-breaking gives low agreement on average
    const = np.zeros(200)
    vals = [_jaccard_random_ties(const, const, rng) for _ in range(50)]
    assert np.mean(vals) < 0.2


def test_small_p_limit_is_log_reach_not_degree() -> None:
    g = ig.Graph.Erdos_Renyi(n=150, p=0.04, directed=False).connected_components().giant()
    reach = compute_reach_curves(g)
    dg = decay_increments(reach.shape[1])
    s_small = PowerQuantifier(1e-4).eval(reach) @ dg
    limit = np.log(reach) @ dg
    tau_limit = kendalltau(s_small, limit)[0]
    assert tau_limit > 0.999
    # the first-order expansion holds
    assert np.allclose(s_small, dg.sum() + 1e-4 * limit, atol=1e-6)


def test_tie_stats_constant_and_distinct() -> None:
    deg = np.array([1, 1, 2, 2])
    u, tied, resolved = _tie_stats(np.array([1.0, 2.0, 3.0, 4.0]), deg)
    assert u == 1.0 and tied == 0.0 and resolved == 1.0
    u, tied, resolved = _tie_stats(np.ones(4), deg)
    assert tied == 1.0 and resolved == 0.0
