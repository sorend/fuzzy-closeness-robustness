"""Experiment 1: Large-scale controlled error-injection benchmark across 24 real + 4 synthetic networks."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import random
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import igraph as ig
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from robust_qgc import (
    ExponentialQuantifier,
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
    unique_value_ratio,
)

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "data" / "cache" / "benchmarks"
OUT_DIR = ROOT / "results" / "exp1"
OUT_DIR.mkdir(parents=True, exist_ok=True)


QUANTIFIERS = [
    PowerQuantifier(0.1),
    PowerQuantifier(0.25),
    PowerQuantifier(0.5),
    PowerQuantifier(0.75),
    PowerQuantifier(1.0),
    PowerQuantifier(1.5),
    PowerQuantifier(2.0),
    PowerQuantifier(3.0),
    PowerQuantifier(4.0),
    PowerQuantifier(6.0),
    ExponentialQuantifier(-3.0),
    ExponentialQuantifier(3.0),
    PiecewiseLinearQuantifier(0.3, 0.8, label="yager_most"),
    StepQuantifier(0.5),
]

EXP_DECAY_QUANTS = [
    PowerQuantifier(0.25),
    PowerQuantifier(1.0),
    PowerQuantifier(2.0),
]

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


def _load_graph(path: Path) -> ig.Graph:
    edges = []
    max_v = 0
    with open(path) as f:
        for line in f:
            u, v = map(int, line.split())
            edges.append((u, v))
            if u > max_v:
                max_v = u
            if v > max_v:
                max_v = v
    g = ig.Graph(n=max_v + 1, edges=edges, directed=False)
    g.simplify(multiple=True, loops=True)
    return g


def _build_synthetic_networks() -> list[tuple[str, str, ig.Graph]]:
    # igraph generators draw from Python's `random` module; seed it so these (unreported)
    # auxiliary synthetic networks are reproducible. The released exp1_raw.csv.gz predates
    # this seed, so its synthetic rows are not reproducible and are excluded from all summaries.
    random.seed(2026)
    rng = np.random.default_rng(2026)
    nets = []
    # 1. Erdos-Renyi
    g_er = ig.Graph.Erdos_Renyi(n=500, p=0.02, directed=False).connected_components().giant()
    nets.append(("synth_er_500", "Synthetic", g_er))
    # 2. Barabasi-Albert scale-free
    g_ba = ig.Graph.Barabasi(n=500, m=4, directed=False)
    nets.append(("synth_ba_500", "Synthetic", g_ba))
    # 3. Watts-Strogatz small-world
    g_ws = ig.Graph.Watts_Strogatz(dim=1, size=500, nei=4, p=0.05)
    nets.append(("synth_ws_500", "Synthetic", g_ws))
    # 4. Stochastic Block Model (5 communities of 100)
    pref = [[0.08 if i == j else 0.004 for j in range(5)] for i in range(5)]
    g_sbm = ig.Graph.SBM(pref_matrix=pref, block_sizes=[100] * 5, directed=False).connected_components().giant()
    nets.append(("synth_sbm_500", "Synthetic", g_sbm))
    _ = rng
    return nets


def _apply_perturbation(
    g: ig.Graph, mech: str, q: float, rng: np.random.Generator
) -> tuple[ig.Graph, np.ndarray | None]:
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


def _compute_all_methods(g: ig.Graph, include_betw: bool) -> dict[str, np.ndarray]:
    reach = compute_reach_curves(g, directed=False)
    scores = qgc_multi_from_reach(reach, QUANTIFIERS, decay="harmonic")
    # Exponential decay sensitivity variants
    exp_scores = qgc_multi_from_reach(reach, EXP_DECAY_QUANTS, decay="exponential", delta=0.5)
    for k, v in exp_scores.items():
        scores[f"expdecay_{k}"] = v
    # Classic baselines (harmonic already equals linear (p=1), keep classic names too)
    baselines = compute_classic_baselines(g, reach=reach, include_betweenness=include_betw)
    for k, v in baselines.items():
        if k != "harmonic":
            scores[f"base_{k}"] = v
    return scores


def _run_one_network(
    net_id: str,
    domain: str,
    edgelist: list[tuple[int, int]],
    n_nodes: int,
    n_reps: int = 10,
    seed_offset: int = 0,
) -> list[dict]:
    g = ig.Graph(n=n_nodes, edges=edgelist, directed=False)
    g.simplify(multiple=True, loops=True)
    # Include betweenness for n <= 2500 (still very fast)
    include_betw = n_nodes <= 2500

    clean_scores = _compute_all_methods(g, include_betw=include_betw)
    clean_uniq = {m: unique_value_ratio(s) for m, s in clean_scores.items()}

    rows: list[dict] = []
    for s_idx, (mech, q_val) in enumerate(SCENARIOS):
        rng = np.random.default_rng(10000 + seed_offset * 100 + s_idx)
        for rep in range(n_reps):
            g_pert, surv = _apply_perturbation(g, mech, q_val, rng)
            pert_scores = _compute_all_methods(g_pert, include_betw=include_betw)
            for method, s_clean_full in clean_scores.items():
                s_c = s_clean_full if surv is None else s_clean_full[surv]
                s_p = pert_scores[method]
                rows.append(
                    {
                        "network": net_id,
                        "domain": domain,
                        "n": n_nodes,
                        "mechanism": mech,
                        "q": q_val,
                        "rep": rep,
                        "method": method,
                        "jaccard_5": topk_jaccard(s_c, s_p, k_frac=0.05),
                        "jaccard_10": topk_jaccard(s_c, s_p, k_frac=0.10),
                        "rbo_95": rbo(s_c, s_p, p=0.95),
                        "kendall_tau": kendall_tau(s_c, s_p),
                        "spearman_rho": spearman_rho(s_c, s_p),
                        "unique_ratio": clean_uniq[method],
                    }
                )
    return rows


def main() -> None:
    t0 = time.time()
    with open(BENCH_DIR / "metadata.json") as f:
        meta = json.load(f)

    tasks: list[tuple[str, str, list[tuple[int, int]], int, int]] = []
    for idx, m in enumerate(meta):
        g = _load_graph(BENCH_DIR / f"{m['id']}.edgelist")
        tasks.append((m["id"], m["domain"], g.get_edgelist(), g.vcount(), idx))

    for s_i, (nid, dom, g_syn) in enumerate(_build_synthetic_networks()):
        tasks.append((nid, dom, g_syn.get_edgelist(), g_syn.vcount(), len(meta) + s_i))

    print(f"Running Experiment 1 across {len(tasks)} networks x {len(SCENARIOS)} scenarios x 10 reps...", flush=True)
    all_rows: list[dict] = []

    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=int(os.environ.get("QGC_WORKERS", "2")), mp_context=mp_ctx) as ex:
        futs = {
            ex.submit(_run_one_network, nid, dom, el, n, 10, idx): (nid, n)
            for nid, dom, el, n, idx in tasks
        }
        for fut in as_completed(futs):
            nid, n = futs[fut]
            res = fut.result()
            all_rows.extend(res)
            print(f"  done {nid:22s} (n={n:4d}): {len(res)} rows ({time.time() - t0:.1f}s)", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_parquet(OUT_DIR / "exp1_raw.parquet", index=False) if False else df.to_csv(
        OUT_DIR / "exp1_raw.csv.gz", index=False, compression="gzip"
    )

    # Aggregate to per-(network, mechanism, q, method) mean across 10 replicates
    net_agg = (
        df.groupby(["network", "domain", "n", "mechanism", "q", "method"], as_index=False)[
            ["jaccard_5", "jaccard_10", "rbo_95", "kendall_tau", "spearman_rho", "unique_ratio"]
        ]
        .mean()
    )
    net_agg.to_csv(OUT_DIR / "exp1_per_network.csv", index=False)

    # Summary across the 24 REAL networks (excluding Synthetic)
    real_agg = net_agg[net_agg["domain"] != "Synthetic"]
    summary = (
        real_agg.groupby(["mechanism", "q", "method"], as_index=False)[
            ["jaccard_5", "jaccard_10", "rbo_95", "kendall_tau", "spearman_rho", "unique_ratio"]
        ]
        .agg(["mean", "std"])
    )
    summary.columns = [f"{a}_{b}" if b else a for a, b in summary.columns]
    summary.to_csv(OUT_DIR / "exp1_real_summary.csv", index=False)

    # Print key diagnostic table + statistical tests (Kill-Test Check!)
    print("\n================ EXPERIMENT 1 SUMMARY (24 REAL NETWORKS) ================")
    power_methods = [f"r^{p:g}" if p != 1.0 else "linear (p=1)" for p in (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)]
    classic_methods = ["linear (p=1)", "base_wf_closeness", "base_decay_0.5", "base_decay_0.8", "base_degree", "base_pagerank", "base_eigenvector", "base_kcore"]

    stat_rows = []
    for mech, q_val in SCENARIOS:
        sub = real_agg[(real_agg["mechanism"] == mech) & (real_agg["q"] == q_val)]
        piv_j5 = sub.pivot(index="network", columns="method", values="jaccard_5")
        piv_rbo = sub.pivot(index="network", columns="method", values="rbo_95")

        means_j5 = piv_j5.mean()
        means_rbo = piv_rbo.mean()

        best_qgc_j5 = max(power_methods, key=lambda m: means_j5[m])
        best_classic_j5 = max([m for m in classic_methods if m in means_j5], key=lambda m: means_j5[m])
        best_qgc_rbo = max(power_methods, key=lambda m: means_rbo[m])
        best_classic_rbo = max([m for m in classic_methods if m in means_rbo], key=lambda m: means_rbo[m])

        # Wilcoxon paired tests: best_qgc vs harmonic (linear p=1) and vs best_classic
        def _wilcox(a: pd.Series, b: pd.Series) -> float:
            diff = (a - b).dropna()
            if np.all(np.abs(diff) < 1e-12):
                return 1.0
            _, pval = wilcoxon(diff)
            return float(pval)

        p_vs_harm_j5 = _wilcox(piv_j5[best_qgc_j5], piv_j5["linear (p=1)"])
        p_vs_cls_j5 = _wilcox(piv_j5[best_qgc_j5], piv_j5[best_classic_j5])
        p_vs_harm_rbo = _wilcox(piv_rbo[best_qgc_rbo], piv_rbo["linear (p=1)"])
        p_vs_cls_rbo = _wilcox(piv_rbo[best_qgc_rbo], piv_rbo[best_classic_rbo])

        delta_harm_j5 = means_j5[best_qgc_j5] - means_j5["linear (p=1)"]
        delta_cls_j5 = means_j5[best_qgc_j5] - means_j5[best_classic_j5]
        delta_harm_rbo = means_rbo[best_qgc_rbo] - means_rbo["linear (p=1)"]
        delta_cls_rbo = means_rbo[best_qgc_rbo] - means_rbo[best_classic_rbo]

        win_vs_harm_j5 = int((piv_j5[best_qgc_j5] > piv_j5["linear (p=1)"] + 1e-9).sum())
        win_vs_harm_rbo = int((piv_rbo[best_qgc_rbo] > piv_rbo["linear (p=1)"] + 1e-9).sum())

        print(
            f"{mech:26s} q={q_val:.2f} | "
            f"J5: bestQ={best_qgc_j5:12s} ({means_j5[best_qgc_j5]:.4f}) vs harm ({means_j5['linear (p=1)']:.4f}, d={delta_harm_j5:+.4f}, p={p_vs_harm_j5:.1e}, {win_vs_harm_j5}/24) "
            f"vs bestCls={best_classic_j5:17s} ({means_j5[best_classic_j5]:.4f}, d={delta_cls_j5:+.4f}) | "
            f"RBO: bestQ={best_qgc_rbo:12s} ({means_rbo[best_qgc_rbo]:.4f}) vs harm ({means_rbo['linear (p=1)']:.4f}, d={delta_harm_rbo:+.4f}, {win_vs_harm_rbo}/24) "
            f"vs bestCls={best_classic_rbo:17s} ({means_rbo[best_classic_rbo]:.4f}, d={delta_cls_rbo:+.4f})"
        )
        stat_rows.append(
            {
                "mechanism": mech,
                "q": q_val,
                "best_qgc_j5": best_qgc_j5,
                "best_qgc_j5_val": means_j5[best_qgc_j5],
                "harmonic_j5_val": means_j5["linear (p=1)"],
                "delta_harm_j5": delta_harm_j5,
                "p_vs_harm_j5": p_vs_harm_j5,
                "wins_vs_harm_j5": win_vs_harm_j5,
                "best_classic_j5": best_classic_j5,
                "best_classic_j5_val": means_j5[best_classic_j5],
                "delta_cls_j5": delta_cls_j5,
                "p_vs_cls_j5": p_vs_cls_j5,
                "best_qgc_rbo": best_qgc_rbo,
                "best_qgc_rbo_val": means_rbo[best_qgc_rbo],
                "harmonic_rbo_val": means_rbo["linear (p=1)"],
                "delta_harm_rbo": delta_harm_rbo,
                "p_vs_harm_rbo": p_vs_harm_rbo,
                "wins_vs_harm_rbo": win_vs_harm_rbo,
                "best_classic_rbo": best_classic_rbo,
                "best_classic_rbo_val": means_rbo[best_classic_rbo],
                "delta_cls_rbo": delta_cls_rbo,
                "p_vs_cls_rbo": p_vs_cls_rbo,
                "yager_j5": means_j5["yager_most"],
                "yager_rbo": means_rbo["yager_most"],
            }
        )

    pd.DataFrame(stat_rows).to_csv(OUT_DIR / "exp1_stat_tests.csv", index=False)
    print(f"\nExperiment 1 completed in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
