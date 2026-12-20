"""Tests for the empirical CVaR/VaR conventions and DKW helpers (revision workstream E3)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from robust_qgc import UncertainGraph, cvar_lower, dkw_cvar_confidence_radius, var_lower
from robust_qgc.uncertain import dkw_cvar_required_samples


def _formula(x: np.ndarray, alpha: float) -> float:
    """Reference implementation of the agreed empirical CVaR convention (1-based order statistics)."""
    xs = np.sort(np.asarray(x, dtype=float))
    M = xs.size
    am = alpha * M
    K = int(round(am)) if abs(am - round(am)) < 1e-9 else int(math.floor(am))
    total = float(np.sum(xs[:K]))
    if abs(am - K) > 1e-9:
        total += (am - K) * xs[K]  # X_(K+1) in 1-based indexing
    return total / am


def _rockafellar_uryasev(x: np.ndarray, alpha: float) -> float:
    """sup_eta {eta - E[(eta - X)_+] / alpha} under the empirical distribution (attained at a sample point)."""
    xs = np.asarray(x, dtype=float)
    return max(eta - np.mean(np.maximum(eta - xs, 0.0)) / alpha for eta in xs)


@pytest.mark.parametrize("M", [1, 3, 7, 10, 20, 37, 300])
@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.1, 0.25, 0.3, 0.5, 0.7, 0.99, 1.0])
def test_cvar_matches_formula_and_variational_form(M: int, alpha: float) -> None:
    rng = np.random.default_rng(M * 1000 + int(alpha * 100))
    x = rng.random(M)
    est = cvar_lower(x, alpha)
    assert est == pytest.approx(_formula(x, alpha), abs=1e-12)
    assert est == pytest.approx(_rockafellar_uryasev(x, alpha), abs=1e-12)


def test_alpha_one_is_mean_and_never_reads_past_end() -> None:
    x = np.array([[0.1, 0.9], [0.4, 0.2], [0.7, 0.5]])
    np.testing.assert_allclose(cvar_lower(x, 1.0), x.mean(axis=0))
    # alpha * M integer up to floating error: 0.1 * 300 = 30.000000000000004
    y = np.random.default_rng(0).random((300, 4))
    srt = np.sort(y, axis=0)
    np.testing.assert_allclose(cvar_lower(y, 0.1), srt[:30].mean(axis=0), rtol=0, atol=1e-15)


def test_small_alpha_returns_minimum() -> None:
    x = np.array([0.5, 0.2, 0.9, 0.3])
    assert cvar_lower(x, 0.1) == pytest.approx(0.2)  # alpha * M = 0.4 < 1


def test_cvar_monotone_in_alpha_and_bounded_by_mean() -> None:
    x = np.random.default_rng(1).random((53, 6))
    alphas = [0.02, 0.05, 0.1, 0.2, 0.33, 0.5, 0.8, 1.0]
    vals = np.array([cvar_lower(x, a) for a in alphas])
    assert np.all(np.diff(vals, axis=0) >= -1e-12)
    np.testing.assert_allclose(vals[-1], x.mean(axis=0))


def test_cvar_rejects_bad_alpha() -> None:
    with pytest.raises(ValueError):
        cvar_lower(np.ones(5), 0.0)
    with pytest.raises(ValueError):
        cvar_lower(np.ones(5), 1.5)


@pytest.mark.parametrize("M,alpha", [(10, 0.25), (300, 0.1), (80, 0.1), (3, 0.9), (7, 0.5), (500, 0.05)])
def test_var_is_lower_empirical_quantile(M: int, alpha: float) -> None:
    x = np.random.default_rng(M).random(M)
    xs = np.sort(x)
    # F_hat^{-1}(alpha) = smallest x with F_hat(x) >= alpha
    expected = min(v for v in xs if np.mean(x <= v) >= alpha - 1e-12)
    assert float(var_lower(x, alpha)) == pytest.approx(expected)


def test_var_matches_previous_numpy_lower_convention_for_paper_settings() -> None:
    x = np.random.default_rng(3).random((300, 5))
    np.testing.assert_allclose(var_lower(x, 0.1), np.quantile(x, 0.1, axis=0, method="lower"))
    z = np.random.default_rng(4).random((80, 5))
    np.testing.assert_allclose(var_lower(z, 0.1), np.quantile(z, 0.1, axis=0, method="lower"))


def test_dkw_radius_clip_and_required_samples() -> None:
    r = dkw_cvar_confidence_radius(500, 300, alpha=0.1, delta=0.05)
    assert r == pytest.approx(1.2847494926078085)
    assert dkw_cvar_confidence_radius(500, 300, alpha=0.1, delta=0.05, clip=True) == 1.0
    m_req = dkw_cvar_required_samples(500, alpha=0.1, epsilon=1.0, delta=0.05)
    assert dkw_cvar_confidence_radius(500, m_req, 0.1) <= 1.0
    assert dkw_cvar_confidence_radius(500, m_req - 1, 0.1) > 1.0


def test_expected_edge_count_world_is_most_probable_with_fixed_size() -> None:
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
    probs = np.array([0.9, 0.2, 0.6, 0.4])
    ug = UncertainGraph(n=4, edges=edges, probs=probs)
    g = ug.expected_edge_count_world()  # round(2.1) = 2 edges: the two most probable
    assert sorted(tuple(sorted(e)) for e in g.get_edgelist()) == [(0, 1), (2, 3)]
    th = ug.threshold_world(0.5)
    assert sorted(tuple(sorted(e)) for e in th.get_edgelist()) == [(0, 1), (2, 3)]


def test_most_probable_path_reliability_closeness() -> None:
    # path 0-1-2 with p = 0.5 and 0.8: reliabilities from node 0 are 0.5 (to 1) and 0.4 (to 2)
    ug = UncertainGraph(n=3, edges=np.array([[0, 1], [1, 2]]), probs=np.array([0.5, 0.8]))
    s = ug.weighted_neglogp_harmonic()
    assert s[0] == pytest.approx((0.5 + 0.4) / 2, rel=1e-6)
    assert s[1] == pytest.approx((0.5 + 0.8) / 2, rel=1e-6)
