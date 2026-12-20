"""Tests for the revised observed-graph perturbation-bootstrap selector (agent E5)."""

from __future__ import annotations

import sys
from pathlib import Path

import igraph as ig
import numpy as np
import pytest

from robust_qgc import (
    PowerQuantifier,
    SelectionResult,
    StabilityEstimate,
    apply_mechanism_spec,
    compute_reach_curves,
    estimate_perturbation_stability,
    qgc_multi_from_reach,
    rbo,
    select_by_perturbation_bootstrap,
)
from robust_qgc.selector import _apply_mechanism

CANDS = [PowerQuantifier(p) for p in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)]


def _legacy_select(g_obs, mechanism, q_est, candidates, n_boot, rng):
    """Verbatim logic of the pre-revision selector (RBO metric)."""
    r_obs = compute_reach_curves(g_obs, directed=False)
    s_obs = qgc_multi_from_reach(r_obs, candidates)
    acc = {c.name: [] for c in candidates}
    for _ in range(n_boot):
        g_b, surv = _apply_mechanism(g_obs, mechanism, q_est, rng)
        s_b = qgc_multi_from_reach(compute_reach_curves(g_b), candidates)
        for c in candidates:
            ref = s_obs[c.name] if surv is None else s_obs[c.name][surv]
            acc[c.name].append(rbo(ref, s_b[c.name], p=0.95))
    mean = {k: float(np.mean(v)) for k, v in acc.items()}
    return max(candidates, key=lambda c: mean[c.name]), mean


@pytest.fixture(scope="module")
def karate() -> ig.Graph:
    return ig.Graph.Famous("Zachary")


@pytest.mark.parametrize("mech", ["missing_edges", "spurious_edges", "nodes_missing", "nonresponse_reconstructed"])
def test_selector_backward_compatible(karate, mech):
    best_old, mean_old = _legacy_select(karate, mech, 0.2, CANDS, 5, np.random.default_rng(11))
    res = select_by_perturbation_bootstrap(
        karate, mechanism=mech, q_est=0.2, candidates=CANDS, n_boot=5, rng=np.random.default_rng(11)
    )
    assert isinstance(res, SelectionResult)
    assert res.selected_quantifier.p == best_old.p
    assert res.method == "bootstrap_rbo"
    for k, v in mean_old.items():
        assert res.scores_by_quantifier[k] == pytest.approx(v, abs=1e-12)
    assert set(res.draws_by_quantifier) == {c.name for c in CANDS}
    assert all(v.shape == (5,) for v in res.draws_by_quantifier.values())


def test_estimate_shapes_prefix_and_concat(karate):
    est = estimate_perturbation_stability(
        karate, "missing_edges", q_est=0.2, candidates=CANDS, n_boot=4,
        metrics=("rbo", "kendall", "jaccard"), references=("self", "harmonic"),
        rng=np.random.default_rng(3),
    )
    assert isinstance(est, StabilityEstimate)
    assert set(est.values) == {f"{r}_{m}" for r in ("self", "harmonic") for m in ("rbo", "kendall", "jaccard")}
    for v in est.values.values():
        assert v.shape == (4, len(CANDS))
        assert np.all(np.isfinite(v))
    # For p = 1 the self reference *is* the harmonic reference.
    j1 = [c.p for c in CANDS].index(1.0)
    np.testing.assert_allclose(est.values["self_rbo"][:, j1], est.values["harmonic_rbo"][:, j1])
    # Prefix means use the first draws only.
    m2 = est.mean("self_rbo", n_boot=2)
    np.testing.assert_allclose(list(m2.values()), est.values["self_rbo"][:2].mean(axis=0))
    more = estimate_perturbation_stability(
        karate, "missing_edges", q_est=0.2, candidates=CANDS, n_boot=3,
        metrics=("rbo", "kendall", "jaccard"), references=("self", "harmonic"),
        rng=np.random.default_rng(4),
    )
    both = est.concat(more)
    assert both.values["self_rbo"].shape == (7, len(CANDS))
    np.testing.assert_allclose(both.values["self_rbo"][:4], est.values["self_rbo"])
    # The first draws reproduce a shorter run with the same seed (draw order is preserved).
    short = estimate_perturbation_stability(
        karate, "missing_edges", q_est=0.2, candidates=CANDS, n_boot=2, rng=np.random.default_rng(3)
    )
    np.testing.assert_allclose(short.values["self_rbo"], est.values["self_rbo"][:2])


def test_compound_mechanism_survivor_mapping(karate):
    rng = np.random.default_rng(7)
    g_b, surv = apply_mechanism_spec(
        karate, (("nodes_missing", 0.2), ("missing_edges", 0.1), ("nodes_missing", 0.2)), 0.0, rng
    )
    assert surv is not None
    assert surv.size == g_b.vcount()
    assert np.all(np.diff(surv) > 0) and surv.max() < karate.vcount()
    # every surviving edge must exist in the original graph under the survivor mapping
    for u, v in g_b.get_edgelist():
        assert karate.are_adjacent(int(surv[u]), int(surv[v]))


def test_callable_mechanism_and_identity(karate):
    def identity(g, rng):
        return g.copy(), None

    res = select_by_perturbation_bootstrap(karate, mechanism=identity, candidates=CANDS, n_boot=2)
    # With no perturbation every candidate is perfectly self-stable -> tie -> first candidate.
    assert all(v == pytest.approx(1.0) for v in res.scores_by_quantifier.values())
    assert res.selected_quantifier.p == CANDS[0].p


def test_harmonic_reference_and_kendall(karate):
    res = select_by_perturbation_bootstrap(
        karate, mechanism="spurious_edges", q_est=0.2, candidates=CANDS, n_boot=3,
        metric="kendall", reference="harmonic", rng=np.random.default_rng(1),
    )
    assert res.method == "bootstrap_harmonic_kendall"
    assert all(-1.0 <= v <= 1.0 for v in res.scores_by_quantifier.values())
    with pytest.raises(ValueError):
        select_by_perturbation_bootstrap(karate, mechanism="missing_edges", n_boot=1, reference="bogus")


def test_misspec_configs():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from exp5_selector_revision import misspec_configs

    cfgs = misspec_configs("missing_edges", 0.2)
    labels = [c[0] for c in cfgs]
    assert labels[:2] == ["rate_half", "rate_double"]
    assert cfgs[0][2] == pytest.approx(0.1) and cfgs[1][2] == pytest.approx(0.4)
    assert "wrongmech:missing_edges" not in labels and "wrongmech:spurious_edges" in labels
    mixed = misspec_configs((("nonresponse_reconstructed", 0.2), ("spurious_edges", 0.1)), 0.2)
    ml = [c[0] for c in mixed]
    assert "component:nonresponse_reconstructed" in ml and "component:spurious_edges" in ml
    # the non-response component at 0.2 is not duplicated as a wrong-mechanism run
    assert "wrongmech:nonresponse_reconstructed" not in ml
    assert mixed[0][1] == (("nonresponse_reconstructed", 0.1), ("spurious_edges", 0.05))
