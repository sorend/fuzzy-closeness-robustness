"""Experiment 1h: cross-target recovery (every observed exponent against every clean exponent).

Experiment 1b compared each observed ranking C_p(G') with two clean references: its own
C_p(G) (self-stability) and harmonic closeness C_1(G) (fixed-target recovery).  This
script completes the design: for every clean target exponent p_T and every observed
exponent p_E it records

    A(C_{p_E}(G'), C_{p_T}(G)),    A in {J5, RBO_0.95},

on the identical perturbed graphs (seed scheme of exp1/exp1b:
rng = default_rng(10000 + 100 * network_index + scenario_index), 10 sequential
replicates).  The diagonal p_E = p_T reproduces the exp1b self-stability rows and the
column p_T = 1 reproduces the exp1b fixed-target rows; both are checked against
results/exp1b/fixed_target_raw.csv.gz.

Confirmatory question (one family, Holm): with clean C_0.25(G) as the fixed target, does
observed C_0.25(G') recover it better than observed harmonic H(G')?  Paired network-level
differences d_i = mean_rep A(C_0.25(G'), C_0.25(G)) - mean_rep A(H(G'), C_0.25(G)),
11 scenarios x 2 metrics = 22 tests; percentile bootstrap over networks (B = 10,000,
seed 20261202); two-sided Wilcoxon signed-rank.  Other target exponents are descriptive.

Outputs (results/exp1/):
  exp1h_cross_raw.csv.gz        one row per network x scenario x replicate x (p_E, p_T)
  exp1h_cross_per_network.csv   replicate means
  exp1h_cross_matrix.csv        mean over networks, per scenario and over all scenarios
  exp1h_cross_tests.csv         paired tests (own exponent vs harmonic, for each target)
  exp1h_seed_check.csv          agreement with exp1b on the overlapping cells

Run:
  QGC_WORKERS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python experiments/exp1h_cross_target.py
  uv run python experiments/exp1h_cross_target.py --analysis-only
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import igraph as ig
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from robust_qgc import (
    PowerQuantifier,
    boundary_community_missing,
    combined_missing_spurious,
    compute_reach_curves,
    missing_edges_degree_biased,
    missing_edges_random,
    nodes_missing_random,
    nonresponse_reconstructed,
    qgc_multi_from_reach,
    rbo,
    spurious_edges_random,
    topk_jaccard,
)

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "data" / "cache" / "benchmarks"
OUT_DIR = ROOT / "results" / "exp1"
EXP1B_RAW = ROOT / "results" / "exp1b" / "fixed_target_raw.csv.gz"

PS = (0.1, 0.25, 0.5, 0.75, 1.0, 2.0)
QUANTIFIERS = [PowerQuantifier(p) for p in PS]

# Identical order to exp1/exp1b so that scenario indices (and hence seeds) coincide.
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
METRICS = ["jaccard_5", "rbo_95"]
B_BOOT = 10_000
BOOT_SEED = 20261202
TOL = 1e-9
PRIMARY_TARGET = 0.25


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


def _scores(g: ig.Graph) -> list[np.ndarray]:
    reach = compute_reach_curves(g, directed=False)
    s = qgc_multi_from_reach(reach, QUANTIFIERS, decay="harmonic")
    return [np.asarray(s[q.name]) for q in QUANTIFIERS]


def _run_network(net_id: str, edgelist: list[tuple[int, int]], n: int, idx: int) -> list[dict]:
    g = ig.Graph(n=n, edges=edgelist, directed=False)
    g.simplify(multiple=True, loops=True)
    clean = _scores(g)
    rows: list[dict] = []
    for s_idx, (mech, q_val) in enumerate(SCENARIOS):
        rng = np.random.default_rng(10000 + idx * 100 + s_idx)
        for rep in range(N_REPS):
            g_p, surv = _apply_perturbation(g, mech, q_val, rng)
            noisy = _scores(g_p)
            for i_t, p_t in enumerate(PS):
                ref = clean[i_t] if surv is None else clean[i_t][surv]
                for i_e, p_e in enumerate(PS):
                    est = noisy[i_e]
                    rows.append(
                        {
                            "network": net_id,
                            "mechanism": mech,
                            "q": q_val,
                            "rep": rep,
                            "p_est": p_e,
                            "p_target": p_t,
                            "jaccard_5": topk_jaccard(ref, est, k_frac=0.05),
                            "rbo_95": rbo(ref, est, p=0.95),
                        }
                    )
    return rows


def run() -> pd.DataFrame:
    t0 = time.time()
    workers = int(os.environ.get("QGC_WORKERS", "2"))
    with open(BENCH_DIR / "metadata.json") as f:
        meta = json.load(f)
    tasks = []
    for idx, m in enumerate(meta):
        g = _load_graph(BENCH_DIR / f"{m['id']}.edgelist")
        tasks.append((m["id"], g.get_edgelist(), g.vcount(), idx))
    tasks.sort(key=lambda t: -t[2])
    print(f"Cross-target: {len(tasks)} networks x {len(SCENARIOS)} scenarios x {N_REPS} reps, {workers} workers", flush=True)
    rows: list[dict] = []
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        futs = {ex.submit(_run_network, *t): t[0] for t in tasks}
        for fut in as_completed(futs):
            rows.extend(fut.result())
            print(f"  done {futs[fut]:22s} ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "exp1h_cross_raw.csv.gz", index=False, compression="gzip")
    print(f"Done in {time.time() - t0:.0f}s; {len(df)} rows", flush=True)
    return df


def _pname(p: float) -> str:
    return "linear (p=1)" if np.isclose(p, 1.0) else f"r^{p:g}"


def seed_check(raw: pd.DataFrame) -> pd.DataFrame:
    """Compare overlapping cells with exp1b (diagonal = self, p_T = 1 column = target)."""
    b = pd.read_csv(EXP1B_RAW, usecols=["network", "mechanism", "q", "rep", "estimator", "estimand", "jaccard_5", "rbo_95"])
    out = []
    for p in PS:
        name = _pname(p)
        diag = raw[np.isclose(raw.p_est, p) & np.isclose(raw.p_target, p)]
        col = raw[np.isclose(raw.p_est, p) & np.isclose(raw.p_target, 1.0)]
        for estimand, mine in (("self", diag), ("target", col)):
            ref = b[(b.estimator == name) & (b.estimand == estimand)]
            m = mine.merge(ref, on=["network", "mechanism", "q", "rep"], suffixes=("", "_1b"))
            out.append(
                {
                    "p": p,
                    "exp1b_estimand": estimand,
                    "n_rows": len(m),
                    "max_abs_diff_j5": float((m.jaccard_5 - m.jaccard_5_1b).abs().max()),
                    "max_abs_diff_rbo": float((m.rbo_95 - m.rbo_95_1b).abs().max()),
                }
            )
    return pd.DataFrame(out)


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty(p.size)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (p.size - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def analyse(raw: pd.DataFrame) -> None:
    per_net = raw.groupby(["network", "mechanism", "q", "p_est", "p_target"], as_index=False)[METRICS].mean()
    per_net.to_csv(OUT_DIR / "exp1h_cross_per_network.csv", index=False)

    mat = per_net.groupby(["mechanism", "q", "p_target", "p_est"], as_index=False)[METRICS].mean()
    allm = per_net.groupby(["network", "p_target", "p_est"], as_index=False)[METRICS].mean()
    allm = allm.groupby(["p_target", "p_est"], as_index=False)[METRICS].mean()
    allm.insert(0, "q", 0.0)
    allm.insert(0, "mechanism", "ALL_SCENARIOS_MEAN")
    pd.concat([mat, allm], ignore_index=True).to_csv(OUT_DIR / "exp1h_cross_matrix.csv", index=False)

    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    for p_t in [p for p in PS if not np.isclose(p, 1.0)]:
        sub = per_net[np.isclose(per_net.p_target, p_t)]
        for mech, q in SCENARIOS + [("ALL_SCENARIOS_MEAN", 0.0)]:
            if mech == "ALL_SCENARIOS_MEAN":
                s = sub.groupby(["network", "p_est"], as_index=False)[METRICS].mean()
            else:
                s = sub[(sub.mechanism == mech) & np.isclose(sub.q, q)]
            for metric in METRICS:
                piv = s.pivot(index="network", columns="p_est", values=metric)
                own = piv[[c for c in piv.columns if np.isclose(c, p_t)][0]]
                harm = piv[[c for c in piv.columns if np.isclose(c, 1.0)][0]]
                d = (own - harm).to_numpy()
                idx = rng.integers(0, d.size, size=(B_BOOT, d.size))
                lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
                pw = 1.0 if np.all(np.abs(d) < TOL) else float(wilcoxon(d).pvalue)
                best = piv.mean().idxmax()
                rows.append(
                    {
                        "p_target": p_t,
                        "mechanism": mech,
                        "q": q,
                        "metric": metric,
                        "mean_own": float(own.mean()),
                        "mean_harmonic_obs": float(harm.mean()),
                        "mean_diff": float(d.mean()),
                        "ci_lo": float(lo),
                        "ci_hi": float(hi),
                        "wilcoxon_p": pw,
                        "wins": int((d > TOL).sum()),
                        "ties": int((np.abs(d) <= TOL).sum()),
                        "losses": int((d < -TOL).sum()),
                        "best_p_est": float(best),
                        "n_networks": int(d.size),
                        "in_family": bool(np.isclose(p_t, PRIMARY_TARGET) and mech != "ALL_SCENARIOS_MEAN"),
                    }
                )
    tests = pd.DataFrame(rows)
    tests["p_holm"] = np.nan
    fam = tests["in_family"].to_numpy()
    tests.loc[fam, "p_holm"] = holm(tests.loc[fam, "wilcoxon_p"].to_numpy())
    tests.to_csv(OUT_DIR / "exp1h_cross_tests.csv", index=False)

    pd.set_option("display.width", 250)
    print(tests[np.isclose(tests.p_target, PRIMARY_TARGET)].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nAll-scenario mean J5 matrix (rows: clean target p_T, columns: observed p_E):")
    print(allm.pivot(index="p_target", columns="p_est", values="jaccard_5").round(3))


def main() -> None:
    if "--analysis-only" in sys.argv:
        raw = pd.read_csv(OUT_DIR / "exp1h_cross_raw.csv.gz")
    else:
        raw = run()
    chk = seed_check(raw)
    chk.to_csv(OUT_DIR / "exp1h_seed_check.csv", index=False)
    print(chk.to_string(index=False))
    analyse(raw)


if __name__ == "__main__":
    main()
