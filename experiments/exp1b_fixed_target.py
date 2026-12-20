"""Experiment 1b (revised): self-stability versus fixed-target recovery on identical perturbations.

Estimands (all computed on the SAME perturbed graph G' for every estimator M):
  * fixed-target recovery: agreement of M(G') with the FIXED clean target C_harm(G)
    (harmonic closeness of the unobserved clean graph, restricted to observed nodes
    for node-loss scenarios);
  * self-stability: agreement of M(G') with M(G) (each estimator's own clean ranking).

Perturbations reuse the seed scheme of experiments/exp1_error_injection.py
(rng = default_rng(10000 + 100 * network_index + scenario_index), 10 sequential
replicates), so the perturbed graphs coincide with those of the self-stability
benchmark as long as robust_qgc.perturbations is unchanged.  An independent RNG
(seed 30000 + 100 * network_index + scenario_index) is used only for the
random-tie-breaking sensitivity metric.

Output: results/exp1b/fixed_target_raw.csv.gz (one row per network x scenario x
replicate x estimator x estimand).  Statistics: exp1b_fixed_target_analysis.py.

Run:
  QGC_WORKERS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python experiments/exp1b_fixed_target.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import igraph as ig
import numpy as np
import pandas as pd

from robust_qgc import (
    PiecewiseLinearQuantifier,
    PowerQuantifier,
    StepQuantifier,
    boundary_community_missing,
    combined_missing_spurious,
    compute_classic_baselines,
    compute_reach_curves,
    kendall_tau,
    missing_edges_degree_biased,
    missing_edges_random,
    nodes_missing_random,
    nonresponse_reconstructed,
    qgc_multi_from_reach,
    rbo,
    spearman_rho,
    spurious_edges_random,
    topk_jaccard,
)

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "data" / "cache" / "benchmarks"
OUT_DIR = ROOT / "results" / "exp1b"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Full exponent grid of the self-stability benchmark plus p = 0.2 (lower end of the
# previously proposed default range [0.2, 0.5]).
POWER_PS = (0.1, 0.2, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
QUANTIFIERS = [PowerQuantifier(p) for p in POWER_PS] + [
    PiecewiseLinearQuantifier(0.3, 0.8, label="yager_most"),
    StepQuantifier(0.5),
]
BASELINES = ("decay_0.5", "decay_0.8", "wf_closeness", "degree", "pagerank", "eigenvector", "kcore")

# Identical order to exp1 so that scenario indices (and hence seeds) coincide.
SCENARIOS: list[tuple[str, float]] = [
    ("missing_edges", 0.10),
    ("missing_edges", 0.20),
    ("spurious_edges", 0.10),
    ("spurious_edges", 0.20),
    ("degree_biased_peripheral", 0.20),
    ("degree_biased_hub_fatigue", 0.20),
    ("nonresponse_reconstructed", 0.20),
    ("nonresponse_reconstructed", 0.30),
    ("nodes_missing", 0.20),
    ("boundary_community", 0.20),
    ("combined_noise", 0.10),
]
N_REPS = 10


def _load_graph(path: Path) -> ig.Graph:
    edges = []
    max_v = 0
    with open(path) as f:
        for line in f:
            u, v = map(int, line.split())
            edges.append((u, v))
            max_v = max(max_v, u, v)
    g = ig.Graph(n=max_v + 1, edges=edges, directed=False)
    g.simplify(multiple=True, loops=True)
    return g


def _apply_perturbation(g: ig.Graph, mech: str, q: float, rng: np.random.Generator):
    if mech == "missing_edges":
        return missing_edges_random(g, q, rng), None
    if mech == "spurious_edges":
        return spurious_edges_random(g, q, rng), None
    if mech == "degree_biased_peripheral":
        return missing_edges_degree_biased(g, q, rng, bias="peripheral", gamma=1.0), None
    if mech == "degree_biased_hub_fatigue":
        return missing_edges_degree_biased(g, q, rng, bias="hub_fatigue", gamma=1.0), None
    if mech == "nonresponse_reconstructed":
        return nonresponse_reconstructed(g, q, rng), None
    if mech == "nodes_missing":
        return nodes_missing_random(g, q, rng)
    if mech == "boundary_community":
        return boundary_community_missing(g, q, rng)
    if mech == "combined_noise":
        return combined_missing_spurious(g, q, q, rng), None
    raise ValueError(f"Unknown mechanism {mech}")


def _all_scores(g: ig.Graph) -> dict[str, np.ndarray]:
    reach = compute_reach_curves(g, directed=False)
    scores = qgc_multi_from_reach(reach, QUANTIFIERS, decay="harmonic")
    base = compute_classic_baselines(g, reach=reach, include_betweenness=False)
    for k in BASELINES:
        scores[f"base_{k}"] = base[k]
    return scores


def _topk_random_ties(scores: np.ndarray, k: int, rng: np.random.Generator) -> set[int]:
    """Top-k set with ties broken uniformly at random (instead of by node index)."""
    perm = rng.permutation(scores.size)
    order = np.lexsort((perm, -np.asarray(scores, dtype=np.float64)))
    return set(order[:k].tolist())


def _jaccard_random_ties(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, k_frac: float = 0.05) -> float:
    n = a.size
    k = min(n, max(5, int(round(k_frac * n))))
    s1 = _topk_random_ties(a, k, rng)
    s2 = _topk_random_ties(b, k, rng)
    return len(s1 & s2) / len(s1 | s2)


def _run_network(net_id: str, domain: str, edgelist: list[tuple[int, int]], n: int, idx: int) -> list[dict]:
    g = ig.Graph(n=n, edges=edgelist, directed=False)
    g.simplify(multiple=True, loops=True)
    clean = _all_scores(g)
    target_full = clean["linear (p=1)"]  # == harmonic closeness C_harm(G)

    rows: list[dict] = []
    for s_idx, (mech, q_val) in enumerate(SCENARIOS):
        rng = np.random.default_rng(10000 + idx * 100 + s_idx)
        tie_rng = np.random.default_rng(30000 + idx * 100 + s_idx)
        for rep in range(N_REPS):
            g_p, surv = _apply_perturbation(g, mech, q_val, rng)
            noisy = _all_scores(g_p)
            target = target_full if surv is None else target_full[surv]
            deg_noisy = noisy["base_degree"]
            for est, s_p in noisy.items():
                own_clean = clean[est] if surv is None else clean[est][surv]
                deg_rho = spearman_rho(s_p, deg_noisy)
                for estimand, ref in (("target", target), ("self", own_clean)):
                    rows.append(
                        {
                            "network": net_id,
                            "domain": domain,
                            "n": n,
                            "mechanism": mech,
                            "q": q_val,
                            "rep": rep,
                            "estimator": est,
                            "estimand": estimand,
                            "jaccard_5": topk_jaccard(ref, s_p, k_frac=0.05),
                            "jaccard_5_randties": _jaccard_random_ties(ref, s_p, tie_rng),
                            "rbo_95": rbo(ref, s_p, p=0.95),
                            "kendall_tau": kendall_tau(ref, s_p),
                            "spearman_rho": spearman_rho(ref, s_p),
                            "spearman_with_degree_noisy": deg_rho,
                        }
                    )
    return rows


def main() -> None:
    t0 = time.time()
    workers = int(os.environ.get("QGC_WORKERS", "2"))
    with open(BENCH_DIR / "metadata.json") as f:
        meta = json.load(f)
    tasks = []
    for idx, m in enumerate(meta):
        g = _load_graph(BENCH_DIR / f"{m['id']}.edgelist")
        tasks.append((m["id"], m["domain"], g.get_edgelist(), g.vcount(), idx))
    tasks.sort(key=lambda t: -t[3])  # largest first for load balance

    print(f"Fixed-target experiment: {len(tasks)} networks x {len(SCENARIOS)} scenarios x {N_REPS} reps, {workers} workers", flush=True)
    all_rows: list[dict] = []
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        futs = {ex.submit(_run_network, *t): t[0] for t in tasks}
        for fut in as_completed(futs):
            rows = fut.result()
            all_rows.extend(rows)
            print(f"  done {futs[fut]:22s} ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "fixed_target_raw.csv.gz", index=False, compression="gzip")
    print(f"Done in {time.time() - t0:.0f}s; {len(df)} rows")


if __name__ == "__main__":
    main()
