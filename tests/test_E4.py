"""Tests for E4 (R12): adversarial attack budgets, exact search, margins and censoring summaries."""

from __future__ import annotations

from itertools import combinations

import igraph as ig
import numpy as np
import pytest

from robust_qgc import (
    BreakdownResult,
    PowerQuantifier,
    censored_budget_summary,
    compute_reach_curves,
    exact_decoy_addition_search,
    exact_edit_search,
    exact_incident_deletion_search,
    qgc_from_reach,
    targeted_incident_deletion_breakdown,
    topk_margin,
)
from robust_qgc.breakdown import _rank_of_node, _reach_fast


def _karate() -> ig.Graph:
    g = ig.Graph.Famous("Zachary")
    g.simplify()
    return g


def test_breakdown_result_fields_backward_compatible() -> None:
    fields = list(BreakdownResult.__dataclass_fields__)
    assert fields == ["target_node", "initial_rank", "k", "budget_used", "demoted", "final_rank"]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_reach_fast_matches_reference(seed: int) -> None:
    import random

    random.seed(seed)
    g = ig.Graph.Erdos_Renyi(n=40, p=0.06 + 0.02 * seed)
    a = compute_reach_curves(g)
    b = _reach_fast(g)
    assert a.shape == b.shape
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(compute_reach_curves(_karate()), _reach_fast(_karate()))


def test_topk_margin_sign_and_scale_invariance() -> None:
    g = _karate()
    q = PowerQuantifier(1.0)
    s = qgc_from_reach(compute_reach_curves(g), q)
    order = np.argsort(-s, kind="mergesort")
    k = 5
    for v in order[:k]:
        m = topk_margin(s, int(v), k)
        assert m["abs"] >= 0.0
        m2 = topk_margin(3.0 * s + 1.0, int(v), k)
        assert m2["z"] == pytest.approx(m["z"])
    m_out = topk_margin(s, int(order[k + 3]), k)
    assert m_out["abs"] <= 0.0


def _brute_force_min_incident(g, v, k, q, max_size):
    nbrs = g.neighbors(v)
    for size in range(1, max_size + 1):
        for combo in combinations(nbrs, size):
            h = g.copy()
            h.delete_edges(h.get_eids([(v, u) for u in combo], directed=False))
            s = qgc_from_reach(compute_reach_curves(h), q)
            if _rank_of_node(s, v) > k:
                return size
    return None


def test_exact_incident_search_matches_brute_force_and_bounds_greedy() -> None:
    g = _karate()
    k = 5
    for p in (0.25, 4.0):
        q = PowerQuantifier(p)
        s = qgc_from_reach(compute_reach_curves(g), q)
        order = np.argsort(-s, kind="mergesort")
        for v in order[2:5]:
            v = int(v)
            ex = exact_incident_deletion_search(g, v, k, q, max_evaluations=100000)
            assert ex.complete
            assert ex.min_budget == _brute_force_min_incident(g, v, k, q, g.degree(v))
            gr = targeted_incident_deletion_breakdown(g, v, k, q, max_budget=20)
            if gr.demoted:
                # a successful greedy attack is an upper bound on the exact minimum
                assert ex.min_budget <= gr.budget_used


def test_exact_search_certified_lower_bound_semantics() -> None:
    g = _karate()
    q = PowerQuantifier(1.0)
    v = 33  # karate top hub needs several incident deletions
    ex = exact_incident_deletion_search(g, v, 5, q, max_size=2)
    assert ex.min_budget is None and not ex.complete
    assert ex.lower_bound == 3 and ex.max_size_checked == 2
    # evaluation cap stops before a size that would exceed it
    ex2 = exact_incident_deletion_search(g, v, 5, q, max_evaluations=20)
    assert ex2.max_size_checked == 1 and ex2.lower_bound == 2


def test_exact_decoy_never_touches_target() -> None:
    g = _karate()
    q = PowerQuantifier(1.0)
    ex = exact_decoy_addition_search(g, 33, 5, q, max_size=1)
    n = g.vcount()
    expected = n * (n - 1) // 2 - g.ecount() - (n - 1 - g.degree(33))
    assert ex.n_candidates == expected


def test_exact_edit_search_already_demoted() -> None:
    g = _karate()
    q = PowerQuantifier(1.0)
    s = qgc_from_reach(compute_reach_curves(g), q)
    low = int(np.argsort(s)[0])
    ex = exact_edit_search(g, low, 5, q, deletions=[], additions=[])
    assert ex.min_budget == 0 and ex.complete


def test_censored_budget_summary() -> None:
    b = [1, 3, 20, 20, 5, 20]
    d = [True, True, True, False, True, False]
    out = censored_budget_summary(b, d, cap=20)
    assert out["n"] == 6
    assert out["success_rate"] == pytest.approx(4 / 6)
    assert out["restricted_mean"] == pytest.approx(np.mean(b))
    assert out["mean_if_success"] == pytest.approx((1 + 3 + 20 + 5) / 4)
    assert out["km_median"] == 5.0  # successes sorted 1,3,5,20; F(5) = 3/6
    out2 = censored_budget_summary([20, 20, 4], [False, False, True], cap=20)
    assert np.isnan(out2["km_median"])


def test_max_candidates_default_and_full_variant() -> None:
    g = ig.Graph.Barabasi(60, 3)
    g.simplify()
    q = PowerQuantifier(2.0)
    s = qgc_from_reach(compute_reach_curves(g), q)
    v = int(np.argsort(-s, kind="mergesort")[0])
    assert g.degree(v) > 5
    a = targeted_incident_deletion_breakdown(g, v, 5, q, max_budget=10)
    b = targeted_incident_deletion_breakdown(g, v, 5, q, max_budget=10, max_candidates=20)
    assert a == b
    c = targeted_incident_deletion_breakdown(g, v, 5, q, max_budget=10, max_candidates=None)
    d = targeted_incident_deletion_breakdown(g, v, 5, q, max_budget=10, max_candidates=4)
    for r in (c, d):
        assert r.initial_rank <= 5 and 0 <= r.budget_used <= 10
        if r.demoted:
            ex = exact_incident_deletion_search(g, v, 5, q, max_size=r.budget_used, max_evaluations=50000)
            assert ex.min_budget is None or ex.min_budget <= r.budget_used
