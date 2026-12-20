"""Unit tests verifying mathematical identities, perturbation bounds, and risk measures."""

from __future__ import annotations

import igraph as ig
import numpy as np
import pytest

from robust_qgc import (
    ExponentialQuantifier,
    PiecewiseLinearQuantifier,
    PowerQuantifier,
    StepQuantifier,
    UncertainGraph,
    certified_pairwise_fraction,
    compute_classic_baselines,
    compute_reach_curves,
    cvar_lower,
    decoy_addition_breakdown,
    dkw_cvar_confidence_radius,
    full_quantifier_suite,
    global_perturbation_bound,
    local_perturbation_bound,
    missing_edges_random,
    nonresponse_reconstructed,
    qgc_exact_owa,
    qgc_from_reach,
    rbo,
    select_by_perturbation_bootstrap,
    spurious_edges_random,
    targeted_incident_deletion_breakdown,
    topk_jaccard,
    var_lower,
)


def _random_graph(n: int, p: float, seed: int, directed: bool = False) -> ig.Graph:
    rng = np.random.default_rng(seed)
    edges = []
    for i in range(n):
        j_start = 0 if directed else i + 1
        for j in range(j_start, n):
            if i != j and rng.random() < p:
                edges.append((i, j))
    return ig.Graph(n=n, edges=edges, directed=directed)


@pytest.mark.parametrize("decay", ["harmonic", "exponential"])
@pytest.mark.parametrize("directed", [False, True])
def test_abel_summation_matches_exact_owa(decay: str, directed: bool) -> None:
    """Verify QGC_from_reach == direct OWA to machine precision (including disconnected graphs)."""
    quants = full_quantifier_suite()
    max_err = 0.0
    for seed, p in [(1, 0.35), (2, 0.12), (3, 0.60), (4, 0.05)]:
        g = _random_graph(18, p, seed=seed, directed=directed)
        reach = compute_reach_curves(g, directed=directed)
        mode = "in" if directed else "all"
        dist_mat = np.asarray(g.distances(mode=mode), dtype=np.float64)
        for q in quants:
            s_abel = qgc_from_reach(reach, q, decay=decay, delta=0.5)
            s_owa = qgc_exact_owa(dist_mat, q, decay=decay, delta=0.5)
            err = float(np.max(np.abs(s_abel - s_owa)))
            max_err = max(max_err, err)
            assert err < 1e-13, f"Mismatch {err} for {q.name}, decay={decay}, dir={directed}"
    assert max_err < 1e-13


def test_perturbation_bounds_and_pairwise_certificates() -> None:
    """Verify Theorem 1 & 2 bounds strictly hold and pairwise order certificates have 0 false certs."""
    rng = np.random.default_rng(7)
    g = ig.Graph.Barabasi(60, 3, directed=False)
    r_clean = compute_reach_curves(g)
    g_perts = [
        missing_edges_random(g, 0.15, rng),
        spurious_edges_random(g, 0.15, rng),
        nonresponse_reconstructed(g, 0.25, rng),
    ]
    quants = [
        PowerQuantifier(0.25),
        PowerQuantifier(0.5),
        PowerQuantifier(1.0),
        PowerQuantifier(2.0),
        PowerQuantifier(4.0),
        ExponentialQuantifier(-3.0),
        ExponentialQuantifier(3.0),
        PiecewiseLinearQuantifier(0.3, 0.8),
        StepQuantifier(0.5),
    ]
    for g_p in g_perts:
        r_p = compute_reach_curves(g_p)
        for q in quants:
            s_c = qgc_from_reach(r_clean, q)
            s_p = qgc_from_reach(r_p, q)
            actual = np.abs(s_p - s_c)
            b_glob = global_perturbation_bound(r_clean, r_p, q)
            b_loc = local_perturbation_bound(r_clean, r_p, q)

            assert np.all(actual <= b_loc + 1e-12), f"Local bound violated for {q.name}"
            assert np.all(b_loc <= b_glob + 1e-12), f"Local > global for {q.name}"

            # Check every certified pair strictly keeps its order
            n = s_c.size
            for i in range(n):
                for j in range(i + 1, n):
                    if abs(s_c[i] - s_c[j]) > b_loc[i] + b_loc[j] + 1e-12:
                        assert np.sign(s_c[i] - s_c[j]) == np.sign(s_p[i] - s_p[j])

            cert_frac = certified_pairwise_fraction(s_c, b_loc)
            assert 0.0 <= cert_frac <= 1.0


def test_cvar_coherence_properties() -> None:
    """Verify exact CVaR^-_alpha axioms (monotonicity in alpha, translation, superadditivity)."""
    rng = np.random.default_rng(99)
    X = rng.uniform(0.0, 1.0, size=(250, 10))
    Y = rng.uniform(0.0, 1.0, size=(250, 10))

    # alpha=1 equals mean
    np.testing.assert_allclose(cvar_lower(X, 1.0), np.mean(X, axis=0), atol=1e-12)
    # Monotone increasing in alpha: CVaR_0.05 <= CVaR_0.1 <= CVaR_0.5 <= E[X]
    c05 = cvar_lower(X, 0.05)
    c10 = cvar_lower(X, 0.10)
    c50 = cvar_lower(X, 0.50)
    c100 = cvar_lower(X, 1.0)
    assert np.all(c05 <= c10 + 1e-12)
    assert np.all(c10 <= c50 + 1e-12)
    assert np.all(c50 <= c100 + 1e-12)
    # CVaR^-_alpha <= VaR_alpha
    v10 = var_lower(X, 0.10)
    assert np.all(c10 <= v10 + 1e-12)
    # Translation equivariance & positive homogeneity
    np.testing.assert_allclose(cvar_lower(2.5 * X + 1.3, 0.15), 2.5 * cvar_lower(X, 0.15) + 1.3, atol=1e-12)
    # Superadditivity (utility form of subadditivity of coherent risk -CVaR^-):
    assert np.all(cvar_lower(X + Y, 0.15) >= cvar_lower(X, 0.15) + cvar_lower(Y, 0.15) - 1e-12)
    # Non-integer alpha * M check: M=3, alpha=0.5 -> k_exact=1.5 -> (x0 + 0.5*x1)/1.5
    small = np.array([1.0, 4.0, 10.0])
    assert abs(cvar_lower(small, 0.5) - (1.0 + 0.5 * 4.0) / 1.5) < 1e-12
    # DKW confidence radius
    rad = dkw_cvar_confidence_radius(100, 1000, 0.1, 0.05)
    assert rad > 0


def test_metrics_breakdown_and_selector() -> None:
    """Verify RBO, Jaccard, baselines, breakdown points, and bootstrap selector."""
    g = ig.Graph.Famous("Zachary")
    reach = compute_reach_curves(g)
    baselines = compute_classic_baselines(g, reach=reach)
    # Harmonic baseline equals PowerQuantifier(1.0)
    np.testing.assert_allclose(baselines["harmonic"], qgc_from_reach(reach, PowerQuantifier(1.0)), atol=1e-13)
    assert rbo(baselines["harmonic"], baselines["harmonic"]) == pytest.approx(1.0, abs=1e-9)
    assert topk_jaccard(baselines["harmonic"], baselines["harmonic"], k=5) == 1.0

    # Breakdown on Zachary's karate club
    q_lin = PowerQuantifier(1.0)
    top_node = int(np.argmax(baselines["harmonic"]))
    res_del = targeted_incident_deletion_breakdown(g, top_node, k=3, quantifier=q_lin, max_budget=15)
    assert res_del.budget_used >= 1
    res_add = decoy_addition_breakdown(g, top_node, k=3, quantifier=q_lin, max_budget=15)
    assert res_add.budget_used >= 1

    # Selector runs cleanly on observed graph only
    sel = select_by_perturbation_bootstrap(
        g, mechanism="spurious_edges", q_est=0.15, n_boot=4, rng=np.random.default_rng(5)
    )
    assert sel.selected_quantifier.p > 0
