"""Reproducibility and preprocessing tests (agent REPRO)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import igraph as ig
import numpy as np
import pytest

from robust_qgc import (
    PowerQuantifier,
    compute_reach_curves,
    missing_edges_random,
    nodes_missing_random,
    qgc_multi_from_reach,
)

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "data" / "cache" / "benchmarks"
sys.path.insert(0, str(ROOT / "data"))


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_build_lcc_symmetrizes_and_simplifies() -> None:
    dl = _load_module("download_datasets", ROOT / "data" / "download_datasets.py")
    # directed arcs a->b and b->a, a duplicate, and a separate small component
    edges = [("a", "b"), ("b", "a"), ("a", "b"), ("b", "c"), ("x", "y")]
    g = dl._build_lcc_graph(edges)
    assert not g.is_directed()
    assert g.vcount() == 3 and g.ecount() == 2
    assert g.is_simple() and g.is_connected()
    assert sorted(g.vs["orig_id"]) == ["a", "b", "c"]


@pytest.mark.skipif(not (BENCH_DIR / "metadata.json").exists(), reason="datasets not downloaded")
def test_cached_benchmarks_match_catalog_metadata() -> None:
    meta = json.load(open(BENCH_DIR / "metadata.json"))
    assert len(meta) == 24
    for m in meta:
        edges = np.loadtxt(BENCH_DIR / f"{m['id']}.edgelist", dtype=np.int64, ndmin=2)
        g = ig.Graph(n=int(edges.max()) + 1, edges=edges.tolist(), directed=False)
        assert g.is_simple(), m["id"]
        assert g.is_connected(), m["id"]
        assert (g.vcount(), g.ecount()) == (m["n"], m["m"]), m["id"]


def test_node_loss_renormalizes_on_survivors() -> None:
    g = ig.Graph.Famous("Zachary")
    rng = np.random.default_rng(0)
    sub, surv = nodes_missing_random(g, 0.2, rng)
    assert sub.vcount() == surv.size == g.vcount() - round(0.2 * g.vcount())
    assert np.all(np.diff(surv) > 0)
    reach = compute_reach_curves(sub)
    # reach is normalized by the surviving N = n_surv - 1, so a node's final reach is
    # (size of its component in the perturbed graph - 1) / (n_surv - 1)
    comp = sub.connected_components()
    sizes = np.asarray(comp.sizes())[np.asarray(comp.membership)]
    np.testing.assert_allclose(reach[:, -1], (sizes - 1) / (sub.vcount() - 1))


def test_seeded_perturbation_pipeline_is_deterministic() -> None:
    g = ig.Graph.Famous("Zachary")
    quants = [PowerQuantifier(p) for p in (0.25, 1.0, 4.0)]

    def run(seed: int) -> dict[str, np.ndarray]:
        gp = missing_edges_random(g, 0.2, np.random.default_rng(seed))
        return qgc_multi_from_reach(compute_reach_curves(gp), quants)

    a, b = run(10000), run(10000)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_perturbation_models_edge_and_node_counts() -> None:
    from robust_qgc import (
        boundary_community_missing,
        combined_missing_spurious,
        missing_edges_degree_biased,
        nonresponse_reconstructed,
        spurious_edges_random,
    )

    g = ig.Graph.Famous("Zachary")
    n, m = g.vcount(), g.ecount()
    rng = np.random.default_rng(1)

    g_sp = spurious_edges_random(g, 0.2, rng)
    assert g_sp.is_simple() and g_sp.ecount() == m + round(0.2 * m)
    assert set(map(tuple, g.get_edgelist())) <= set(map(tuple, g_sp.get_edgelist()))

    for bias in ("peripheral", "hub_fatigue"):
        g_db = missing_edges_degree_biased(g, 0.2, rng, bias=bias)
        assert g_db.ecount() == m - round(0.2 * m)
        assert set(map(tuple, g_db.get_edgelist())) <= set(map(tuple, g.get_edgelist()))
    with pytest.raises(ValueError):
        missing_edges_degree_biased(g, 0.2, rng, bias="unknown")

    g_nr = nonresponse_reconstructed(g, 0.3, rng)
    assert g_nr.vcount() == n and g_nr.ecount() <= m

    sub, surv = boundary_community_missing(g, 0.2, rng)
    assert sub.vcount() == surv.size == n - round(0.2 * n)

    g_cb = combined_missing_spurious(g, 0.1, 0.1, rng)
    assert g_cb.is_simple() and g_cb.ecount() == m - round(0.1 * m) + round(0.1 * m)

    # directed input is collapsed to a simple undirected graph
    gd = ig.Graph(n=3, edges=[(0, 1), (1, 0), (1, 2)], directed=True)
    assert missing_edges_random(gd, 0.0, rng).ecount() == 2


@pytest.mark.skipif(not (BENCH_DIR / "football.edgelist").exists()
                    or not (ROOT / "experiments" / "runtime_benchmark.py").exists(),
                    reason="datasets not downloaded or runtime benchmark not included")
def test_runtime_benchmark_measure_smoke() -> None:
    rb = _load_module("runtime_benchmark", ROOT / "experiments" / "runtime_benchmark.py")
    row = rb._measure(("football", "benchmark", 1))
    assert (row["n"], row["m"]) == (115, 613)
    assert row["total_s_median"] >= row["reach_s_median"] > 0.0
    assert row["peak_rss_mb"] > 0.0
    env = rb._environment()
    assert env["p_grid"] == list(rb.P_GRID) and len(rb.P_GRID) == 10
