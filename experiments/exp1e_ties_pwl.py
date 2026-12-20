"""Experiment 1e: tie-handling audit and piecewise-linear / step quantifier parameter sweep.

Reproduces the exact Experiment 1 perturbations (same scenario list, same seeds
10000 + 100 * network_index + scenario_index, same call order) on the 24 real networks and
re-scores a reduced method set under two tie policies:

* ``index``  - the policy used for every reported benchmark number (stable sort, exact ties
               resolved by ascending node index identically in the clean and perturbed rankings);
* ``random`` - scores quantised at relative resolution 1e-12, ties broken by independent random
               permutations for the clean and perturbed rankings (mean over R_RANDOM draws).

It also sweeps Yager piecewise-linear quantifiers Q_{a,b} over a threshold grid and step
quantifiers Q_alpha over several thresholds, to test whether the conclusions about the single
tested "most" quantifier (a=0.3, b=0.8) and the step median depend on the threshold choice.

Outputs:
  results/exp1/exp1e_raw.csv.gz          replicate-level metrics
  results/exp1/exp1e_tie_summary.csv     24-network means per scenario/method/policy
  results/exp1/exp1e_pwl_summary.csv     PWL/step grid: 24-network mean J5 per scenario
  results/exp1/exp1e_repro_check.csv     max |J5 difference| vs exp1_raw for shared methods

Usage: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python experiments/exp1e_ties_pwl.py [--analyze-only]
Workers: env QGC_WORKERS (default 2).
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

sys.path.insert(0, str(Path(__file__).resolve().parent))

from robust_qgc import (  # noqa: E402
    PiecewiseLinearQuantifier,
    PowerQuantifier,
    StepQuantifier,
    compute_reach_curves,
    kendall_tau,
    qgc_multi_from_reach,
    rbo,
    ties_cross_k,
    topk_jaccard,
    unique_value_ratio,
)

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "data" / "cache" / "benchmarks"
OUT_DIR = ROOT / "results" / "exp1"
R_RANDOM_J = 5
R_RANDOM_RBO = 2

CORE_QUANTS = [
    PowerQuantifier(0.1),
    PowerQuantifier(0.25),
    PowerQuantifier(0.5),
    PowerQuantifier(1.0),
    PowerQuantifier(2.0),
    PowerQuantifier(4.0),
    PiecewiseLinearQuantifier(0.3, 0.8, label="yager_most"),
    StepQuantifier(0.5),
]
PWL_A = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
PWL_B = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
GRID_QUANTS = [
    PiecewiseLinearQuantifier(a, b, label=f"pwl({a:g},{b:g})")
    for a in PWL_A for b in PWL_B if a < b and not (a == 0.0 and b == 1.0) and not (a == 0.3 and b == 0.8)
] + [StepQuantifier(al) for al in (0.1, 0.25, 0.75, 0.9)]


def _scores(g: ig.Graph) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    reach = compute_reach_curves(g, directed=False)
    core = qgc_multi_from_reach(reach, CORE_QUANTS, decay="harmonic")
    n = g.vcount()
    core["base_degree"] = np.asarray(g.degree(), dtype=np.float64) / max(1.0, float(n - 1))
    core["base_kcore"] = np.asarray(g.coreness(), dtype=np.float64)
    grid = qgc_multi_from_reach(reach, GRID_QUANTS, decay="harmonic")
    return core, grid


def _run_network(net_id: str, idx: int, edgelist: list[tuple[int, int]], n_nodes: int) -> list[dict]:
    from exp1_error_injection import SCENARIOS, _apply_perturbation

    g = ig.Graph(n=n_nodes, edges=edgelist, directed=False)
    g.simplify(multiple=True, loops=True)
    clean_core, clean_grid = _scores(g)
    rows: list[dict] = []
    for s_idx, (mech, q_val) in enumerate(SCENARIOS):
        rng = np.random.default_rng(10000 + idx * 100 + s_idx)
        tb_rng = np.random.default_rng(777_000 + idx * 100 + s_idx)
        for rep in range(10):
            g_pert, surv = _apply_perturbation(g, mech, q_val, rng)
            pert_core, pert_grid = _scores(g_pert)
            n_eval = g_pert.vcount()
            k = min(max(5, int(round(0.05 * n_eval))), n_eval)
            for family, cl, pe in (("core", clean_core, pert_core), ("grid", clean_grid, pert_grid)):
                for method, s_full in cl.items():
                    s_c = s_full if surv is None else s_full[surv]
                    s_p = pe[method]
                    rec = {
                        "network": net_id, "mechanism": mech, "q": q_val, "rep": rep,
                        "family": family, "method": method,
                        "j5_index": topk_jaccard(s_c, s_p, k_frac=0.05),
                        "j5_random": float(np.mean([
                            topk_jaccard(s_c, s_p, k_frac=0.05, tie_break="random", rng=tb_rng)
                            for _ in range(R_RANDOM_J)
                        ])),
                        "clean_tie_at_k": ties_cross_k(s_c, k),
                        "pert_tie_at_k": ties_cross_k(s_p, k),
                        "clean_unique_ratio": unique_value_ratio(s_c),
                    }
                    if family == "core":
                        rec["rbo_index"] = rbo(s_c, s_p, p=0.95)
                        rec["rbo_random"] = float(np.mean([
                            rbo(s_c, s_p, p=0.95, tie_break="random", rng=tb_rng) for _ in range(R_RANDOM_RBO)
                        ]))
                        rec["kendall_tau_b"] = kendall_tau(s_c, s_p)
                    rows.append(rec)
    return rows


def run() -> None:
    t0 = time.time()
    meta = json.loads((BENCH_DIR / "metadata.json").read_text())
    from exp1_error_injection import _load_graph

    tasks = []
    for idx, m in enumerate(meta):
        g = _load_graph(BENCH_DIR / f"{m['id']}.edgelist")
        tasks.append((m["id"], idx, g.get_edgelist(), g.vcount()))
    tasks.sort(key=lambda t: -t[3])
    workers = int(os.environ.get("QGC_WORKERS", "2"))
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        futs = {ex.submit(_run_network, *t): t[0] for t in tasks}
        for fut in as_completed(futs):
            rows.extend(fut.result())
            print(f"  done {futs[fut]:22s} ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(OUT_DIR / "exp1e_raw.csv.gz", index=False, compression="gzip")
    print(f"raw written ({time.time() - t0:.0f}s)")


def analyze() -> None:
    df = pd.read_csv(OUT_DIR / "exp1e_raw.csv.gz")
    # Reproducibility check against the original Experiment 1 artifact
    ref = pd.read_csv(OUT_DIR / "exp1_raw.csv.gz")
    ref = ref[ref["domain"] != "Synthetic"][["network", "mechanism", "q", "rep", "method", "jaccard_5", "rbo_95"]]
    core = df[df["family"] == "core"]
    mrg = core.merge(ref, on=["network", "mechanism", "q", "rep", "method"], how="inner")
    chk = (
        mrg.assign(dj=(mrg["j5_index"] - mrg["jaccard_5"]).abs(), dr=(mrg["rbo_index"] - mrg["rbo_95"]).abs())
        .groupby("method")[["dj", "dr"]].max().reset_index()
        .rename(columns={"dj": "max_abs_diff_j5", "dr": "max_abs_diff_rbo"})
    )
    chk["n_rows"] = mrg.groupby("method").size().values
    chk.to_csv(OUT_DIR / "exp1e_repro_check.csv", index=False)
    print(chk.to_string(index=False))

    net = core.groupby(["network", "mechanism", "q", "method"], as_index=False)[
        ["j5_index", "j5_random", "rbo_index", "rbo_random", "kendall_tau_b", "clean_tie_at_k",
         "pert_tie_at_k", "clean_unique_ratio"]
    ].mean()
    net["j5_inflation"] = net["j5_index"] - net["j5_random"]
    net["rbo_inflation"] = net["rbo_index"] - net["rbo_random"]
    summ = net.groupby(["mechanism", "q", "method"], as_index=False).agg(
        j5_index=("j5_index", "mean"), j5_random=("j5_random", "mean"),
        j5_inflation=("j5_inflation", "mean"), j5_inflation_max_net=("j5_inflation", "max"),
        rbo_index=("rbo_index", "mean"), rbo_random=("rbo_random", "mean"),
        rbo_inflation=("rbo_inflation", "mean"), kendall_tau_b=("kendall_tau_b", "mean"),
        frac_clean_tie_at_k=("clean_tie_at_k", "mean"), frac_pert_tie_at_k=("pert_tie_at_k", "mean"),
        clean_unique_ratio=("clean_unique_ratio", "mean"),
    )
    summ.to_csv(OUT_DIR / "exp1e_tie_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(summ.groupby("method")[["j5_index", "j5_random", "j5_inflation", "j5_inflation_max_net",
                                  "rbo_inflation", "kendall_tau_b", "frac_clean_tie_at_k",
                                  "clean_unique_ratio"]].agg(["mean", "max"]).round(4).to_string())

    # PWL / step grid (+ core references) under both tie policies
    allm = df.groupby(["network", "mechanism", "q", "method"], as_index=False)[["j5_index", "j5_random"]].mean()
    pwl = allm.groupby(["mechanism", "q", "method"], as_index=False)[["j5_index", "j5_random"]].mean()
    piv = pwl.pivot_table(index=["mechanism", "q"], columns="method", values="j5_index")
    pivr = pwl.pivot_table(index=["mechanism", "q"], columns="method", values="j5_random")
    pwl_cols = [c for c in piv.columns if c.startswith("pwl(") or c == "yager_most"]
    step_cols = [c for c in piv.columns if c.startswith("step(")]
    out = pd.DataFrame({
        "r0.1": piv["r^0.1"], "harmonic": piv["linear (p=1)"],
        "yager_most": piv["yager_most"],
        "best_pwl": piv[pwl_cols].max(axis=1), "best_pwl_name": piv[pwl_cols].idxmax(axis=1),
        "median_pwl": piv[pwl_cols].median(axis=1), "worst_pwl": piv[pwl_cols].min(axis=1),
        "n_pwl_ge_harmonic": (piv[pwl_cols].values >= piv[["linear (p=1)"]].values).sum(axis=1),
        "n_pwl_ge_r0.1": (piv[pwl_cols].values >= piv[["r^0.1"]].values).sum(axis=1),
        "n_pwl": len(pwl_cols),
        "best_pwl_random": pivr[pwl_cols].max(axis=1), "r0.1_random": pivr["r^0.1"],
        "harmonic_random": pivr["linear (p=1)"],
        "best_step": piv[step_cols].max(axis=1), "best_step_name": piv[step_cols].idxmax(axis=1),
        "best_step_random": pivr[step_cols].max(axis=1),
    }).reset_index()
    out.to_csv(OUT_DIR / "exp1e_pwl_summary.csv", index=False)
    print(out.round(3).to_string(index=False))
    # Long-form grid with tie policies for the record
    pwl.to_csv(OUT_DIR / "exp1e_pwl_grid_long.csv", index=False)


if __name__ == "__main__":
    if "--analyze-only" not in sys.argv:
        run()
    analyze()
