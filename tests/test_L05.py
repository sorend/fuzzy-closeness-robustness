"""Tests for the L05 impute/prune-then-rank helpers (robust_qgc.imputation)."""

from __future__ import annotations

import sys
from pathlib import Path

import igraph as ig
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

from robust_qgc import (  # noqa: E402
    edge_support_scores,
    expected_combined_counts,
    expected_missing_count,
    expected_nonresponse_missing_count,
    expected_spurious_count,
    impute_edges,
    link_prediction_scores,
    nonresponse_reconstructed,
    prune_edges,
)


def _edges(g: ig.Graph) -> set[tuple[int, int]]:
    return {tuple(sorted(e)) for e in g.get_edgelist()}


def test_budgets_invert_the_perturbation_rates() -> None:
    m = 1000
    assert expected_missing_count(int(0.8 * m), 0.2) == 200
    assert expected_spurious_count(int(1.1 * m), 0.1) == 100
    assert expected_combined_counts(m, 0.1, 0.1) == (100, 100)
    # 3 non-respondents among 4 nodes: pi = 6/12 = 0.5 -> lost = m_obs
    assert expected_nonresponse_missing_count(10, 4, 3) == 10
    assert expected_nonresponse_missing_count(10, 4, 1) == 0


def test_resource_allocation_matches_manual() -> None:
    # path 0-1-2 plus star centre 1 with leaf 3; pair (0,2) shares neighbour 1 (deg 3)
    g = ig.Graph(n=5, edges=[(0, 1), (1, 2), (1, 3), (2, 4)])
    pairs, s = link_prediction_scores(g, "ra")
    d = {tuple(p): v for p, v in zip(pairs.tolist(), s.tolist())}
    assert np.isclose(d[(0, 2)], 1 / 3)
    assert np.isclose(d[(1, 4)], 1 / 2)
    assert (0, 1) not in d  # existing edges excluded
    assert (0, 4) not in d  # no common neighbour
    cn_pairs, cn = link_prediction_scores(g, "cn")
    assert set(map(tuple, cn_pairs.tolist())) == set(d)
    assert np.all(cn == 1)


def test_impute_top_adds_best_pairs_and_respects_budget() -> None:
    g = ig.Graph.Famous("Zachary")
    rng = np.random.default_rng(0)
    pairs, s = link_prediction_scores(g, "ra")
    g2, added = impute_edges(g, 5, rng, method="ra", mode="top")
    assert added.shape == (5, 2)
    assert g2.ecount() == g.ecount() + 5
    assert _edges(g).issubset(_edges(g2))
    thr = np.sort(s)[::-1][4]
    d = {tuple(p): v for p, v in zip(pairs.tolist(), s.tolist())}
    assert all(d[tuple(e)] >= thr - 1e-12 for e in added.tolist())
    # budget larger than the candidate set is capped at positive-score candidates
    g3, added3 = impute_edges(g, 10**6, rng, method="ra", mode="top")
    assert added3.shape[0] == pairs.shape[0]
    g4, added4 = impute_edges(g, 7, rng, method="ra", mode="sample")
    assert added4.shape[0] == 7 and len({tuple(e) for e in added4.tolist()}) == 7


def test_impute_restricted_to_node_mask() -> None:
    g = ig.Graph.Famous("Zachary")
    mask = np.zeros(g.vcount(), dtype=bool)
    mask[[0, 1, 2, 3, 8, 13, 30, 32, 33]] = True
    rng = np.random.default_rng(1)
    for meth in ("ra", "pa", "random"):
        _, added = impute_edges(g, 4, rng, method=meth, mode="sample", node_mask=mask)
        assert added.shape[0] == 4
        assert mask[added].all()
        assert not (_edges(g) & {tuple(sorted(e)) for e in added.tolist()})


def test_degree_bias_prefers_hubs() -> None:
    g = ig.Graph.Famous("Zachary")
    deg = np.asarray(g.degree())
    rng = np.random.default_rng(2)
    _, a_hub = impute_edges(g, 10, rng, method="ra", degree_bias=1.0)
    _, a_per = impute_edges(g, 10, rng, method="ra", degree_bias=-1.0)
    assert (deg[a_hub[:, 0]] * deg[a_hub[:, 1]]).mean() > (deg[a_per[:, 0]] * deg[a_per[:, 1]]).mean()


def test_edge_support_and_pruning() -> None:
    # triangle 0-1-2 with pendant 3 on 2, and a long chord 4-5 on a path 2-4-6-5
    g = ig.Graph(n=7, edges=[(0, 1), (1, 2), (0, 2), (2, 3), (2, 4), (4, 6), (6, 5), (4, 5)])
    ecc = edge_support_scores(g, "ecc")
    el = g.get_edgelist()
    e = {tuple(sorted(x)): v for x, v in zip(el, ecc)}
    assert np.isinf(e[(2, 3)])  # degree-1 endpoint protected
    assert np.isclose(e[(0, 1)], 2.0)  # (1 triangle + 1) / min(1, 1)
    assert np.isclose(e[(2, 4)], 1.0 / 2.0)  # no triangle, min(deg-1) = min(3, 2) = 2
    rng = np.random.default_rng(0)
    g2, removed = prune_edges(g, 1, rng, method="ecc")
    assert tuple(sorted(removed[0])) == (2, 4)
    assert g2.ecount() == g.ecount() - 1
    _, removed_all = prune_edges(g, 100, rng, method="cn")
    assert (2, 3) not in {tuple(sorted(x)) for x in removed_all.tolist()}


def test_prune_recovers_random_spurious_edges_on_clustered_graph() -> None:
    rng = np.random.default_rng(3)
    g = ig.Graph.Watts_Strogatz(1, 300, 4, 0.0)
    clean = _edges(g)
    g_obs = g.copy()
    n = g.vcount()
    add = set()
    while len(add) < 60:
        u, v = sorted(rng.integers(0, n, size=2).tolist())
        if u != v and (u, v) not in clean:
            add.add((u, v))
    g_obs.add_edges(list(add))
    _, removed = prune_edges(g_obs, 60, rng, method="ecc")
    prec = np.mean([tuple(sorted(e)) in add for e in removed.tolist()])
    assert prec > 0.9


def test_nonresponse_mask_replay_matches_perturbation() -> None:
    import exp1g_imputation_pipelines as e1g

    g = ig.Graph.Famous("Zachary")
    rng_a = np.random.default_rng(10006)
    rng_b = np.random.default_rng(10006)
    for _ in range(3):
        g_ref = nonresponse_reconstructed(g, 0.3, rng_a)
        g_obs, mask = e1g._perturb(g, "nonresponse_reconstructed", 0.3, rng_b)
        assert _edges(g_ref) == _edges(g_obs)
        lost = _edges(g) - _edges(g_obs)
        assert all(mask[u] and mask[v] for u, v in lost)
        assert mask.sum() == round(0.3 * g.vcount())
