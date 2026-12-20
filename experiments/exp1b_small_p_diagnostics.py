"""Experiment 1b diagnostics: what happens to QGC_p as p decreases (clean benchmark graphs).

Motivation only (not a reduction claim): for fixed positive reach,
    QGC_p(v) = g(1) + p * sum_t Delta g(t) log r_v(t) + O(p^2),
so as p -> 0 the ranking approaches that of the log-reach score
    L(v) = sum_t Delta g(t) log r_v(t),
in which the hop-1 term Delta g(1) log r_v(1) is a monotone function of degree.

Per clean network and exponent p we record
  * Spearman / Kendall tau_b of QGC_p with degree and with C_harm (p = 1);
  * top-5% Jaccard / RBO_0.95 of QGC_p(G) against C_harm(G) (clean definition gap) and against degree;
  * hop-1 share of score variance: Cov(A_1, S) / Var(S) with A_1 = Delta g(1) r_v(1)^p,
    S = QGC_p (exact; shares of all hops sum to one), and Var(A_1) / Var(S);
  * tie diagnostics on the range-normalised score (tolerance 1e-9 of the range):
    unique-value ratio, fraction of tied node pairs, fraction of degree-tied pairs that QGC_p resolves;
  * discrimination: coefficient of variation and range / mean of the raw score (both shrink as O(p)).
The p -> 0 first-order score L is evaluated as well (label "limit_log_reach").

Run:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python experiments/exp1b_small_p_diagnostics.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import igraph as ig
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from robust_qgc import PowerQuantifier, compute_reach_curves, decay_increments, rbo, topk_jaccard

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "data" / "cache" / "benchmarks"
OUT_DIR = ROOT / "results" / "exp1b"
OUT_DIR.mkdir(parents=True, exist_ok=True)

P_GRID = (0.01, 0.05, 0.1, 0.2, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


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


def _tie_stats(s: np.ndarray, deg: np.ndarray) -> tuple[float, float, float]:
    rng_ = float(np.ptp(s))
    if rng_ == 0.0:
        return 1.0 / s.size, 1.0, 0.0
    key = np.round((s - s.min()) / rng_ / 1e-9).astype(np.int64)
    _, counts = np.unique(key, return_counts=True)
    n = s.size
    unique_ratio = counts.size / n
    tied_pairs = float((counts * (counts - 1) / 2).sum()) / (n * (n - 1) / 2)
    # degree-tied pairs resolved by s
    df = pd.DataFrame({"deg": deg, "key": key})
    deg_pairs = 0.0
    same_both = 0.0
    for _, grp in df.groupby("deg"):
        c = len(grp)
        deg_pairs += c * (c - 1) / 2
        vc = grp["key"].value_counts().to_numpy()
        same_both += float((vc * (vc - 1) / 2).sum())
    resolved = 1.0 - same_both / deg_pairs if deg_pairs > 0 else np.nan
    return unique_ratio, tied_pairs, resolved


def _diag(name: str, s: np.ndarray, a1: np.ndarray | None, deg: np.ndarray, harm: np.ndarray) -> dict:
    var_s = float(np.var(s))
    row = {
        "score": name,
        "spearman_degree": float(spearmanr(s, deg)[0]),
        "kendall_degree": float(kendalltau(s, deg)[0]),
        "spearman_harmonic": float(spearmanr(s, harm)[0]),
        "kendall_harmonic": float(kendalltau(s, harm)[0]),
        "j5_vs_harmonic_clean": topk_jaccard(harm, s, k_frac=0.05),
        "rbo_vs_harmonic_clean": rbo(harm, s, p=0.95),
        "j5_vs_degree_clean": topk_jaccard(deg, s, k_frac=0.05),
        "hop1_cov_share": float(np.cov(a1, s, bias=True)[0, 1] / var_s) if a1 is not None and var_s > 0 else np.nan,
        "hop1_var_ratio": float(np.var(a1) / var_s) if a1 is not None and var_s > 0 else np.nan,
        "cv": float(np.std(s) / np.mean(s)) if np.mean(s) != 0 else np.nan,
        "range_over_mean": float(np.ptp(s) / np.mean(s)) if np.mean(s) != 0 else np.nan,
    }
    row["unique_ratio_rel"], row["tied_pair_frac"], row["degree_ties_resolved"] = _tie_stats(s, deg)
    return row


def main() -> None:
    with open(BENCH_DIR / "metadata.json") as f:
        meta = json.load(f)
    rows = []
    for m in meta:
        g = _load_graph(BENCH_DIR / f"{m['id']}.edgelist")
        reach = compute_reach_curves(g)
        n, D = reach.shape
        dg = decay_increments(D, decay="harmonic")
        deg = np.asarray(g.degree(), dtype=float)
        harm = reach @ dg
        for p in P_GRID:
            qr = PowerQuantifier(p).eval(reach)
            s = qr @ dg
            a1 = dg[0] * qr[:, 0]
            row = _diag(f"p={p:g}", s, a1, deg, harm)
            row.update({"network": m["id"], "domain": m["domain"], "n": n, "diameter": D, "p": p})
            rows.append(row)
        # p -> 0 first-order score (only defined when every reach value is positive)
        if np.all(reach[:, 0] > 0):
            logr = np.log(reach)
            L = logr @ dg
            a1 = dg[0] * logr[:, 0]
            row = _diag("limit_log_reach", L, a1, deg, harm)
            row.update({"network": m["id"], "domain": m["domain"], "n": n, "diameter": D, "p": 0.0})
            rows.append(row)
        print(f"done {m['id']}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "small_p_diagnostics_per_network.csv", index=False)
    cols = [c for c in df.columns if c not in ("score", "network", "domain", "n", "diameter", "p")]
    summ = df.groupby(["score", "p"], as_index=False)[cols].agg(["mean", "median", "min", "max"])
    summ.columns = [f"{a}_{b}" if b else a for a, b in summ.columns]
    summ = summ.sort_values("p")
    summ.to_csv(OUT_DIR / "small_p_diagnostics_summary.csv", index=False)
    pd.set_option("display.width", 250)
    show = df.groupby("p")[cols].mean().sort_index()
    print(show.to_string(float_format=lambda x: f"{x:.3f}"))
    print("networks with limit score:", int((df["score"] == "limit_log_reach").sum()))


if __name__ == "__main__":
    main()
