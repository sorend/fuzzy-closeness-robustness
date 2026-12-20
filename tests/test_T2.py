"""Tests for revision workstream T2: QGC conventions, bound attainability, prospective
envelopes, hop-level SNR moments, and the CVaR estimator/radius conventions."""

from __future__ import annotations

import itertools

import igraph as ig
import numpy as np
import pytest

from robust_qgc import (
    ExponentialQuantifier,
    PiecewiseLinearQuantifier,
    PowerQuantifier,
    StepQuantifier,
    compute_classic_baselines,
    compute_reach_curves,
    cvar_dkw_radius_adaptive,
    cvar_lower,
    dkw_cvar_confidence_radius,
    edit_budget_hop1_envelope,
    envelope_local_bound,
    full_quantifier_suite,
    global_perturbation_bound,
    local_perturbation_bound,
    nonresponse_hop1_snr_exact,
    nonresponse_two_hop_loss,
    plugin_reach_envelope,
    qgc_exact_owa,
    qgc_from_reach,
    reach_level_snr_profile,
    spurious_edges_random,
    spurious_hop1_snr_exact,
)
from robust_qgc.bounds import pad_reach


def _er_seeded(n: int, p: float, seed: int) -> ig.Graph:
    rng = np.random.default_rng(seed)
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < p]
    return ig.Graph(n=n, edges=edges, directed=False)


# --------------------------------------------------------------------------- R01


@pytest.mark.parametrize("n", [1, 2, 7])
def test_empty_edge_graph_scores_are_zero(n: int) -> None:
    g = ig.Graph(n=n, directed=False)
    reach = compute_reach_curves(g)
    assert reach.shape == (n, 0)
    for decay in ("harmonic", "exponential"):
        for q in full_quantifier_suite():
            s = qgc_from_reach(reach, q, decay=decay)
            assert s.shape == (n,) and np.all(s == 0.0)
            if n >= 2:
                dist = np.asarray(g.distances(), dtype=np.float64)
                assert np.all(qgc_exact_owa(dist, q, decay=decay) == 0.0)
    if n >= 2:
        base = compute_classic_baselines(g, reach=reach)
        assert np.all(base["harmonic"] == 0.0)


def test_isolated_vertices_score_zero_and_normalization() -> None:
    # Two components plus an isolated vertex; harmonic = (1/(n-1)) sum_u 1/d(u, v)
    g = ig.Graph(n=6, edges=[(0, 1), (1, 2), (3, 4)], directed=False)
    reach = compute_reach_curves(g)
    harm = qgc_from_reach(reach, PowerQuantifier(1.0))
    dist = np.asarray(g.distances(), dtype=np.float64)
    with np.errstate(divide="ignore"):
        inv = np.where(np.isfinite(dist) & (dist > 0), 1.0 / dist, 0.0)
    np.testing.assert_allclose(harm, inv.sum(axis=1) / 5.0, atol=1e-14)
    assert harm[5] == 0.0
    dec = qgc_from_reach(reach, PowerQuantifier(1.0), decay="exponential", delta=0.5)
    pw = np.where(np.isfinite(dist) & (dist > 0), 0.5 ** np.where(np.isfinite(dist), dist, 0), 0.0)
    np.testing.assert_allclose(dec, pw.sum(axis=1) / 5.0, atol=1e-14)


def test_directed_in_out_conventions() -> None:
    g = ig.Graph(n=4, edges=[(0, 1), (1, 2), (2, 3)], directed=True)
    r_in = compute_reach_curves(g, directed=True, direction="in")
    r_out = compute_reach_curves(g, directed=True, direction="out")
    # Node 3 is reached by 2, 1, 0 (in-distances 1, 2, 3); it reaches nobody.
    np.testing.assert_allclose(r_in[3], [1 / 3, 2 / 3, 1.0])
    np.testing.assert_allclose(r_out[3], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(r_out[0], [1 / 3, 2 / 3, 1.0])
    # Out-reach equals in-reach of the reversed graph
    g_rev = ig.Graph(n=4, edges=[(v, u) for u, v in g.get_edgelist()], directed=True)
    np.testing.assert_allclose(r_out, compute_reach_curves(g_rev, directed=True, direction="in"))
    # Default (backward compatible) is in-reach
    np.testing.assert_allclose(compute_reach_curves(g, directed=True), r_in)
    with pytest.raises(ValueError):
        compute_reach_curves(g, directed=True, direction="both")


# --------------------------------------------------------------------------- R02 / L06


def _dist_counts(g: ig.Graph, v: int) -> np.ndarray:
    d = np.asarray(g.distances(source=[v])[0], dtype=float)
    d = d[np.isfinite(d) & (d > 0)].astype(int)
    return np.bincount(d)[1:]


def _pad(a: np.ndarray, k: int) -> np.ndarray:
    return np.concatenate([a, np.zeros(k - a.size, dtype=a.dtype)])


def test_rank_nonequivalence_remark_example_exact() -> None:
    from fractions import Fraction

    g = ig.Graph(n=7, edges=[(0, 1), (0, 2), (1, 2), (1, 4), (1, 6), (2, 3), (3, 4), (3, 5)])
    c = {v: _dist_counts(g, v) for v in (4, 3, 2, 1)}
    assert [list(c[v]) for v in (4, 3, 2, 1)] == [[2, 4], [3, 2, 1], [3, 3], [4, 1, 1]]
    k = 3
    assert np.array_equal(_pad(c[4], k) - _pad(c[3], k), _pad(c[2], k) - _pad(c[1], k))
    D, N = 4, 6  # graph diameter 4
    dg = [Fraction(1, t) - Fraction(1, t + 1) for t in range(1, D)] + [Fraction(1, D)]

    def qgc(v: int) -> Fraction:
        cum = np.cumsum(_pad(c[v], D))
        return sum(dg[t] * Fraction(int(cum[t]), N) ** 3 for t in range(D))

    assert qgc(4) - qgc(3) == Fraction(17, 648)
    assert qgc(2) - qgc(1) == Fraction(-5, 324)
    s = qgc_from_reach(compute_reach_curves(g), PowerQuantifier(3.0))
    assert s[4] - s[3] == pytest.approx(17 / 648) and s[2] - s[1] == pytest.approx(-5 / 324)


def _bounds(g: ig.Graph, gp: ig.Graph, q):
    rc, rp = compute_reach_curves(g), compute_reach_curves(gp)
    actual = np.abs(qgc_from_reach(rp, q) - qgc_from_reach(rc, q))
    return actual, local_perturbation_bound(rc, rp, q), global_perturbation_bound(rc, rp, q)


@pytest.mark.parametrize("p", [0.25, 0.5, 1.0])
def test_global_bound_attained_for_isolated_vertex_concave(p: float) -> None:
    g = _er_seeded(30, 0.15, 3)
    g.delete_edges(g.incident(0))  # v = 0 isolated in G
    gp = g.copy()
    gp.add_edges([(0, 5), (0, 9), (0, 17)])
    actual, loc, glob = _bounds(g, gp, PowerQuantifier(p))
    assert actual[0] > 0
    assert glob[0] == pytest.approx(actual[0], rel=1e-12, abs=1e-14)
    assert loc[0] == pytest.approx(actual[0], rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("p", [1.0, 2.0, 4.0])
def test_global_bound_attained_for_dominating_vertex_convex_deletions(p: float) -> None:
    n = 25
    g = _er_seeded(n, 0.2, 4)
    g.add_edges([(0, u) for u in range(1, n) if not g.are_adjacent(0, u)])  # r_0(t) = 1 for all t
    gp = g.copy()
    gp.delete_edges([g.get_eid(0, u) for u in (1, 2, 3, 4, 5, 6)])
    actual, loc, glob = _bounds(g, gp, PowerQuantifier(p))
    assert glob[0] == pytest.approx(actual[0], rel=1e-12, abs=1e-14)


def test_localized_bound_equals_realized_change_for_monotone_edits() -> None:
    rng = np.random.default_rng(11)
    g = ig.Graph.Barabasi(80, 3, directed=False)
    # pure deletions: concave and linear Q -> equality for every node
    gd = g.copy()
    gd.delete_edges(rng.choice(g.ecount(), size=20, replace=False).tolist())
    for q in (PowerQuantifier(0.25), PowerQuantifier(0.5), PowerQuantifier(1.0), ExponentialQuantifier(-3.0)):
        actual, loc, glob = _bounds(g, gd, q)
        np.testing.assert_allclose(loc, actual, atol=1e-13)
    # pure additions: convex and linear Q -> equality for every node
    ga = spurious_edges_random(g, 0.1, rng)
    for q in (PowerQuantifier(1.0), PowerQuantifier(2.0), PowerQuantifier(4.0), ExponentialQuantifier(3.0)):
        actual, loc, glob = _bounds(g, ga, q)
        np.testing.assert_allclose(loc, actual, atol=1e-13)
    # linear Q: global = localized = realized for monotone edits
    actual, loc, glob = _bounds(g, gd, PowerQuantifier(1.0))
    np.testing.assert_allclose(glob, actual, atol=1e-13)
    # opposite orientation: concave Q under additions is generally strictly loose
    actual, loc, glob = _bounds(g, ga, PowerQuantifier(0.25))
    assert np.all(actual <= loc + 1e-13) and np.any(actual < loc - 1e-6)


# --------------------------------------------------------------------------- R03


def test_hop1_edit_budget_envelope_is_valid() -> None:
    rng = np.random.default_rng(5)
    g = _er_seeded(40, 0.1, 5)
    r = compute_reach_curves(g)
    for _ in range(20):
        gp = g.copy()
        dels = rng.choice(g.ecount(), size=4, replace=False).tolist()
        dropped = [g.es[e].tuple for e in dels]
        gp.delete_edges(dels)
        gp2 = spurious_edges_random(gp, 0.05, rng)
        added = [e for e in gp2.get_edgelist() if not gp.are_adjacent(*e)]
        inc = np.zeros(40)
        for u, v in dropped + added:
            inc[u] += 1
            inc[v] += 1
        rp = compute_reach_curves(gp2)
        rr, pp = pad_reach(r, max(r.shape[1], rp.shape[1])), pad_reach(rp, max(r.shape[1], rp.shape[1]))
        env = edit_budget_hop1_envelope(rr, inc)
        assert np.all(np.abs(pp - rr) <= env + 1e-12)
        for q in (PowerQuantifier(0.25), PowerQuantifier(2.0)):
            b = envelope_local_bound(rr, env, q)
            assert np.all(np.abs(qgc_from_reach(rp, q) - qgc_from_reach(r, q)) <= b + 1e-12)


@pytest.mark.parametrize("t", [2, 3, 4])
def test_single_edit_moves_hop_t_reach_by_almost_one(t: int) -> None:
    """Path P_t (v = 0) plus a disjoint star: one addition makes r_v(t) jump by (N - t + 1)/N."""
    n_leaves = 40
    path = list(range(t))  # nodes 0..t-1 (t nodes)
    hub = t
    leaves = list(range(t + 1, t + 1 + n_leaves))
    n = t + 1 + n_leaves
    edges = [(path[i], path[i + 1]) for i in range(t - 1)] + [(hub, x) for x in leaves]
    g = ig.Graph(n=n, edges=edges, directed=False)
    gp = g.copy()
    gp.add_edge(path[t - 2], hub)  # non-incident to v when t >= 3, incident when t = 2
    r, rp = compute_reach_curves(g), compute_reach_curves(gp)
    w = max(r.shape[1], rp.shape[1])
    r, rp = pad_reach(r, w), pad_reach(rp, w)
    N = n - 1
    jump = rp[0, t - 1] - r[0, t - 1]
    assert jump == pytest.approx((N - (t - 1)) / N)
    # the reverse deletion is equally large
    assert (r - rp)[0, t - 1] == pytest.approx(-(N - (t - 1)) / N)
    # hop-1 change of v is at most (# incident edits)/N
    assert abs(rp[0, 0] - r[0, 0]) <= (1.0 if t == 2 else 0.0) / N + 1e-15


def test_random_deletion_expected_bound() -> None:
    from robust_qgc.bounds import random_deletion_expected_bound
    import random

    random.seed(0)  # igraph's generators use Python's RNG
    g = ig.Graph.Watts_Strogatz(1, 60, 3, 0.1)
    g.simplify()
    assert g.is_connected()
    m, k = g.ecount(), 8
    rng = np.random.default_rng(31)
    r = compute_reach_curves(g)
    # p = 1, harmonic: the bound equals k / m for a connected graph (absolute Murai-Yoshida form)
    np.testing.assert_allclose(random_deletion_expected_bound(g, k, PowerQuantifier(1.0)), k / m, rtol=1e-12)
    for q in (PowerQuantifier(0.25), PowerQuantifier(1.0), PowerQuantifier(2.0), PiecewiseLinearQuantifier(0.3, 0.8)):
        bound = random_deletion_expected_bound(g, k, q)
        s0 = qgc_from_reach(r, q)
        acc = np.zeros(g.vcount())
        reps = 300
        for _ in range(reps):
            gp = g.copy()
            gp.delete_edges(rng.choice(m, size=k, replace=False).tolist())
            acc += np.abs(qgc_from_reach(compute_reach_curves(gp), q) - s0)
        assert np.all(acc / reps <= bound + 1e-12), q.name


def test_certificate_tolerance_excludes_knife_edge_ties() -> None:
    from robust_qgc import certified_pair_errors, certified_pairwise_fraction

    s = np.array([0.2 + 1e-15, 0.0])
    b = np.array([0.2, 0.0])
    target = np.array([0.0, 0.0])  # bound attained exactly: tie in the target graph
    assert certified_pairwise_fraction(s, b) == 1.0  # legacy default (tol = 0)
    assert certified_pairwise_fraction(s, b, tol=1e-12) == 0.0
    res = certified_pair_errors(s, b, target)
    assert res["certified"] == 0.0 and res["false_certified"] == 0.0


def test_plugin_envelope_and_bound_monotone() -> None:
    rng = np.random.default_rng(9)
    g = ig.Graph.Barabasi(60, 2, directed=False)
    r = compute_reach_curves(g)
    rs = [compute_reach_curves(spurious_edges_random(g, 0.1, rng)) for _ in range(8)]
    e90 = plugin_reach_envelope(r, rs, level=0.9)
    e100 = plugin_reach_envelope(r, rs, level=1.0)
    e200 = plugin_reach_envelope(r, rs, level=1.0, inflation=2.0)
    assert np.all(e90 <= e100 + 1e-15) and np.all(e100 <= e200 + 1e-15)
    q = PowerQuantifier(0.5)
    b90, b100 = envelope_local_bound(r, e90, q), envelope_local_bound(r, e100, q)
    assert np.all(b90 <= b100 + 1e-15)
    # envelope covering each draw exactly yields valid bounds for that draw
    for rb in rs:
        w = max(r.shape[1], rb.shape[1])
        env = np.abs(pad_reach(rb, w) - pad_reach(r, w))
        b = envelope_local_bound(r, env, q)
        np.testing.assert_allclose(b, local_perturbation_bound(r, rb, q), atol=1e-14)


# --------------------------------------------------------------------------- R04


def test_snr_profile_matches_equation() -> None:
    rng = np.random.default_rng(1)
    g = _er_seeded(50, 0.1, 1)
    rc = compute_reach_curves(g)
    rps = [compute_reach_curves(spurious_edges_random(g, 0.2, rng)) for _ in range(4)]
    prof = reach_level_snr_profile(rc, rps, max_t=3)
    for t in range(3):
        sig = np.mean((rc[:, t] - rc[:, t].mean()) ** 2)
        noise = np.mean(
            [np.mean(((pad_reach(rp, 3)[:, t] - rc[:, t]) - (pad_reach(rp, 3)[:, t] - rc[:, t]).mean()) ** 2) for rp in rps]
        )
        assert prof["snr"][t] == pytest.approx(sig / (noise + 1e-15), rel=1e-10)


def test_spurious_hop1_exact_moments_match_simulation() -> None:
    g = _er_seeded(40, 0.12, 2)
    d = np.asarray(g.degree(), dtype=float)
    k_add = int(round(0.3 * g.ecount()))
    th = spurious_hop1_snr_exact(d, k_add)
    rng = np.random.default_rng(3)
    N = g.vcount() - 1
    vals = []
    for _ in range(4000):
        gp = spurious_edges_random(g, 0.3, rng)
        delta = (np.asarray(gp.degree(), dtype=float) - d) / N
        vals.append(np.mean((delta - delta.mean()) ** 2))
    assert np.mean(vals) == pytest.approx(th["noise_var"], rel=0.03)
    # the binomial approximation overstates the variance by a factor 1 + O(1/n)
    assert th["noise_var_binomial_approx"] >= th["noise_var"]


def test_nonresponse_hop1_exact_moments_match_simulation() -> None:
    from robust_qgc import nonresponse_reconstructed

    g = ig.Graph.Barabasi(50, 3, directed=False)
    d = np.asarray(g.degree(), dtype=float)
    q = 0.3
    th = nonresponse_hop1_snr_exact(g, int(round(q * 50)))
    rng = np.random.default_rng(4)
    N = 49
    vals, means = [], []
    for _ in range(6000):
        gp = nonresponse_reconstructed(g, q, rng)
        delta = (np.asarray(gp.degree(), dtype=float) - d) / N
        vals.append(np.mean((delta - delta.mean()) ** 2))
        means.append(delta.mean())
    assert np.mean(vals) == pytest.approx(th["noise_var"], rel=0.03)
    assert np.mean(means) == pytest.approx(th["mean_shift"], rel=0.03)


def test_nonresponse_two_hop_loss_exhaustive() -> None:
    """Exact enumeration of all 2^n Bernoulli(q) non-response patterns on a small graph."""
    g = ig.Graph(n=9, edges=[(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 5), (1, 2), (5, 6), (6, 7), (7, 8), (4, 8), (2, 6)])
    n, q, N = g.vcount(), 0.35, 8
    r2 = compute_reach_curves(g)[:, 1]
    edges = np.asarray(g.get_edgelist())
    exp_delta = np.zeros(n)
    cond1, cond0, w1, w0 = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for bits in itertools.product([0, 1], repeat=n):
        nr = np.asarray(bits, dtype=bool)
        w = q ** nr.sum() * (1 - q) ** (n - nr.sum())
        keep = ~(nr[edges[:, 0]] & nr[edges[:, 1]])
        gp = ig.Graph(n=n, edges=edges[keep].tolist())
        rp = pad_reach(compute_reach_curves(gp), 2)[:, 1]
        dlt = rp - r2
        exp_delta += w * dlt
        cond1 += np.where(nr, w * dlt, 0.0)
        w1 += np.where(nr, w, 0.0)
        cond0 += np.where(~nr, w * dlt, 0.0)
        w0 += np.where(~nr, w, 0.0)
    th = nonresponse_two_hop_loss(g, q)
    np.testing.assert_allclose(th["expected_delta2"], exp_delta, atol=1e-12)
    np.testing.assert_allclose(th["cond_mean_nonresp"], cond1 / w1, atol=1e-12)
    np.testing.assert_allclose(th["cond_mean_resp"], cond0 / w0, atol=1e-12)
    # the original sketch's survival probability 1 - q^(c+1) understates the loss by (2 - q)
    assert np.all(th["expected_delta2"] <= 0.0)


def test_nonresponse_two_hop_loss_fixed_count_exhaustive() -> None:
    g = ig.Graph(n=9, edges=[(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 5), (1, 2), (5, 6), (6, 7), (7, 8), (4, 8), (2, 6)])
    n, k = g.vcount(), 4
    r2 = compute_reach_curves(g)[:, 1]
    edges = np.asarray(g.get_edgelist())
    tot, c1, c0, w1, w0 = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    subsets = list(itertools.combinations(range(n), k))
    for sub in subsets:
        nr = np.zeros(n, dtype=bool)
        nr[list(sub)] = True
        keep = ~(nr[edges[:, 0]] & nr[edges[:, 1]])
        dlt = pad_reach(compute_reach_curves(ig.Graph(n=n, edges=edges[keep].tolist())), 2)[:, 1] - r2
        tot += dlt
        c1 += np.where(nr, dlt, 0.0)
        w1 += nr
        c0 += np.where(~nr, dlt, 0.0)
        w0 += ~nr
    th = nonresponse_two_hop_loss(g, k / n, k_nr=k)
    np.testing.assert_allclose(th["expected_delta2"], tot / len(subsets), atol=1e-12)
    np.testing.assert_allclose(th["cond_mean_nonresp"], c1 / w1, atol=1e-12)
    np.testing.assert_allclose(th["cond_mean_resp"], c0 / w0, atol=1e-12)


# --------------------------------------------------------------------------- R06


def _cvar_paper_estimator(x: np.ndarray, alpha: float) -> float:
    """Eq. (cvar_emp) with the convention that the fractional term is omitted when alpha*M is integral."""
    xs = np.sort(x)
    M = xs.size
    am = alpha * M
    k = int(np.floor(am + 1e-12))
    frac = am - k
    tot = xs[:k].sum()
    if frac > 1e-12:
        tot += frac * xs[k]
    return tot / am


@pytest.mark.parametrize("alpha", [0.1, 0.25, 0.5, 0.3, 1.0, 0.01])
def test_cvar_estimator_convention(alpha: float) -> None:
    rng = np.random.default_rng(12)
    x = rng.uniform(size=20)
    assert cvar_lower(x, alpha) == pytest.approx(_cvar_paper_estimator(x, alpha), abs=1e-12)
    if alpha == 1.0:
        assert _cvar_paper_estimator(x, 1.0) == pytest.approx(x.mean())


def test_adaptive_cvar_radius_clipped_and_covering() -> None:
    rng = np.random.default_rng(21)
    support = np.array([0.0, 0.1, 0.3, 0.5, 0.9])
    probs = np.array([0.04, 0.06, 0.2, 0.4, 0.3])
    alpha, delta, n_nodes, M = 0.1, 0.1, 3, 400
    # population lower-tail CVaR_0.1: mass 0.04 at 0, 0.06 at 0.1 -> (0.04*0 + 0.06*0.1)/0.1
    true_cvar = 0.06
    simple = dkw_cvar_confidence_radius(n_nodes, M, alpha, delta)
    fails = 0
    trials = 300
    for _ in range(trials):
        x = rng.choice(support, size=(M, n_nodes), p=probs)
        rad = cvar_dkw_radius_adaptive(x, alpha, delta=delta, score_max=1.0)
        assert np.all(rad <= min(1.0, simple) + 1e-12)
        est = cvar_lower(x, alpha)
        fails += int(np.any(np.abs(est - true_cvar) > rad + 1e-12))
    assert fails / trials <= delta
