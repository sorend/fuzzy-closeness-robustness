"""Statistics for Experiment 1b: fixed-target recovery vs self-stability (network = unit).

For every scenario s, estimator M and metric m in {J5, RBO_0.95} we form the
network-level paired difference
    d_i = mean_rep m(M(G'_i), C_harm(G_i)) - mean_rep m(C_harm(G'_i), C_harm(G_i))
(fixed-target estimand) and the analogous self-stability difference
    d_i = mean_rep m(M(G'_i), M(G_i)) - mean_rep m(C_harm(G'_i), C_harm(G_i)).
Reported: mean difference, percentile bootstrap CI over networks (B = 10,000,
seed 20261202), two-sided Wilcoxon signed-rank p-value (zero differences dropped),
Holm adjustment within two declared families, and win/tie/loss counts.

Families (fixed-target estimand, metrics J5 and RBO):
  FULL    : power exponents {0.1,0.2,0.25,0.5,0.75,1.5,2,3,4,6}, Yager "most",
            decay_0.5, decay_0.8, Wasserman-Faust, degree, PageRank  x 11 scenarios x 2 metrics
  DEFAULT : p in {0.2, 0.25, 0.5}  x 11 scenarios x 2 metrics (the previously proposed default range)
The same families are formed separately for the self-stability estimand.

Run:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python experiments/exp1b_fixed_target_analysis.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "exp1b"

HARM = "linear (p=1)"
POWERS = ["r^0.1", "r^0.2", "r^0.25", "r^0.5", "r^0.75", "r^1.5", "r^2", "r^3", "r^4", "r^6"]
FULL_FAMILY = POWERS + ["yager_most", "base_decay_0.5", "base_decay_0.8", "base_wf_closeness", "base_degree", "base_pagerank"]
DEFAULT_FAMILY = ["r^0.2", "r^0.25", "r^0.5"]
DESCRIPTIVE_ONLY = ["step(0.5)", "base_eigenvector", "base_kcore"]
METRICS = ["jaccard_5", "rbo_95"]
ALL_METRICS = ["jaccard_5", "jaccard_5_randties", "rbo_95", "kendall_tau", "spearman_rho", "spearman_with_degree_noisy"]
SCENARIOS = [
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
B_BOOT = 10_000
BOOT_SEED = 20261202
TOL = 1e-9


def holm(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def boot_ci(d: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, d.size, size=(B_BOOT, d.size))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def wilcox_p(d: np.ndarray) -> float:
    if np.all(np.abs(d) < TOL):
        return 1.0
    return float(wilcoxon(d).pvalue)


def paired_tests(per_net: pd.DataFrame, estimand: str) -> pd.DataFrame:
    rng = np.random.default_rng(BOOT_SEED)
    sub = per_net[per_net["estimand"] == estimand]
    rows = []
    for mech, q in SCENARIOS + [("ALL_SCENARIOS_MEAN", 0.0)]:
        if mech == "ALL_SCENARIOS_MEAN":
            s = sub.groupby(["network", "estimator"], as_index=False)[METRICS].mean()
        else:
            s = sub[(sub["mechanism"] == mech) & np.isclose(sub["q"], q)]
        for metric in METRICS:
            piv = s.pivot(index="network", columns="estimator", values=metric)
            for est in FULL_FAMILY + DESCRIPTIVE_ONLY:
                d = (piv[est] - piv[HARM]).to_numpy()
                lo, hi = boot_ci(d, rng)
                rows.append(
                    {
                        "estimand": estimand,
                        "mechanism": mech,
                        "q": q,
                        "metric": metric,
                        "estimator": est,
                        "mean_estimator": float(piv[est].mean()),
                        "mean_harmonic": float(piv[HARM].mean()),
                        "mean_diff": float(d.mean()),
                        "median_diff": float(np.median(d)),
                        "ci_lo": lo,
                        "ci_hi": hi,
                        "wilcoxon_p": wilcox_p(d),
                        "wins": int((d > TOL).sum()),
                        "ties": int((np.abs(d) <= TOL).sum()),
                        "losses": int((d < -TOL).sum()),
                        "n_networks": int(d.size),
                        "in_full_family": est in FULL_FAMILY and mech != "ALL_SCENARIOS_MEAN",
                        "in_default_family": est in DEFAULT_FAMILY and mech != "ALL_SCENARIOS_MEAN",
                    }
                )
    df = pd.DataFrame(rows)
    df["p_holm_full"] = np.nan
    df["p_holm_default"] = np.nan
    m_full = df["in_full_family"].to_numpy()
    df.loc[m_full, "p_holm_full"] = holm(df.loc[m_full, "wilcoxon_p"].to_numpy())
    m_def = df["in_default_family"].to_numpy()
    df.loc[m_def, "p_holm_default"] = holm(df.loc[m_def, "wilcoxon_p"].to_numpy())
    return df


SCEN_LABEL = {
    ("missing_edges", 0.10): "Missing 0.10",
    ("missing_edges", 0.20): "Missing 0.20",
    ("spurious_edges", 0.10): "Spurious 0.10",
    ("spurious_edges", 0.20): "Spurious 0.20",
    ("degree_biased_peripheral", 0.20): "Peripheral 0.20",
    ("degree_biased_hub_fatigue", 0.20): "Hub fatigue 0.20",
    ("nonresponse_reconstructed", 0.20): "Non-resp 0.20",
    ("nonresponse_reconstructed", 0.30): "Non-resp 0.30",
    ("nodes_missing", 0.20): "Nodes missing 0.20",
    ("boundary_community", 0.20): "Boundary 0.20",
    ("combined_noise", 0.10): "Combined 0.10/0.10",
}


def latex_rows(tests: pd.DataFrame) -> str:
    """Rows for tab:target_recovery (fixed-target estimand): harmonic level and pp differences."""
    cols = ["r^0.1", "r^0.2", "r^0.25", "r^0.5", "r^0.75", "r^1.5", "r^2", "yager_most", "base_decay_0.5", "base_degree", "base_pagerank"]
    t = tests[tests["estimand"] == "target"]
    tex_lab = {
        "Missing 0.10": "Missing edges (0.10)", "Missing 0.20": "Missing edges (0.20)",
        "Spurious 0.10": "Spurious edges (0.10)", "Spurious 0.20": "Spurious edges (0.20)",
        "Peripheral 0.20": "Periph.\\ miss.\\ (0.20)", "Hub fatigue 0.20": "Hub fatigue (0.20)",
        "Non-resp 0.20": "Non-resp.\\ recon.\\ (0.20)", "Non-resp 0.30": "Non-resp.\\ recon.\\ (0.30)",
        "Nodes missing 0.20": "Nodes missing (0.20)", "Boundary 0.20": "Boundary comm.\\ (0.20)",
        "Combined 0.10/0.10": "Combined (0.10/0.10)",
    }
    out = []
    for metric in METRICS:
        out.append(f"% metric = {metric}")
        for (mech, q), lab in list(SCEN_LABEL.items()) + [(("ALL_SCENARIOS_MEAN", 0.0), "All-scenario mean")]:
            s = t[(t["mechanism"] == mech) & np.isclose(t["q"], q) & (t["metric"] == metric)].set_index("estimator")
            cells = [f"{s['mean_harmonic'].iloc[0]:.3f}"]
            for c in cols:
                r = s.loc[c]
                v = 100.0 * r["mean_diff"]
                txt = f"{v:+.1f}".replace("-", "$-$")
                if not np.isnan(r["p_holm_full"]) and r["p_holm_full"] < 0.05:
                    txt += "$^{\\ast}$"
                    if v > 0:
                        txt = "\\textbf{" + txt + "}"
                cells.append(txt)
            w5, w75 = s.loc["r^0.5"], s.loc["r^0.75"]
            cells.append(f"{int(w5['wins'])}/{int(w75['wins'])}")
            name = "\\emph{Mean of 11 scenarios}" if mech == "ALL_SCENARIOS_MEAN" else tex_lab[lab]
            out.append(f"{name} & " + " & ".join(cells) + " \\\\")
    return "\n".join(out) + "\n"


def main() -> None:
    raw = pd.read_csv(OUT_DIR / "fixed_target_raw.csv.gz")
    per_net = raw.groupby(["network", "domain", "n", "mechanism", "q", "estimator", "estimand"], as_index=False)[ALL_METRICS].mean()
    per_net.to_csv(OUT_DIR / "fixed_target_per_network.csv", index=False)

    summ = per_net.groupby(["estimand", "mechanism", "q", "estimator"], as_index=False)[ALL_METRICS].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" if b else a for a, b in summ.columns]
    summ.to_csv(OUT_DIR / "fixed_target_summary.csv", index=False)

    tests = pd.concat([paired_tests(per_net, "target"), paired_tests(per_net, "self")], ignore_index=True)
    tests.to_csv(OUT_DIR / "fixed_target_tests.csv", index=False)
    (OUT_DIR / "tab_target_recovery_rows.tex").write_text(latex_rows(tests))

    # Reference numbers for harmonic(G') against the fixed target (for the selector workstream).
    ref = per_net[(per_net["estimand"] == "target") & (per_net["estimator"] == HARM)]
    ref_s = ref.groupby(["mechanism", "q"], as_index=False)[["jaccard_5", "rbo_95", "kendall_tau", "spearman_rho"]].mean()
    ref_s.to_csv(OUT_DIR / "harmonic_fixed_target_reference.csv", index=False)
    ref[["network", "mechanism", "q", "jaccard_5", "rbo_95", "kendall_tau", "spearman_rho"]].to_csv(
        OUT_DIR / "harmonic_fixed_target_reference_per_network.csv", index=False
    )

    pd.set_option("display.width", 250)
    t = tests[(tests["estimand"] == "target")]
    print("=== Harmonic(G') vs fixed clean target C_harm(G): mean over 24 networks ===")
    print(ref_s.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    for metric in METRICS:
        print(f"\n=== FIXED TARGET, {metric}: mean diff vs harmonic [95% CI]  Holm-full p  W/T/L ===")
        for (mech, q), lab in list(SCEN_LABEL.items()) + [(("ALL_SCENARIOS_MEAN", 0.0), "All-scenario mean")]:
            s = t[(t["mechanism"] == mech) & np.isclose(t["q"], q) & (t["metric"] == metric)]
            h = s["mean_harmonic"].iloc[0]
            parts = []
            for est in ["r^0.1", "r^0.2", "r^0.25", "r^0.5", "r^0.75", "r^1.5", "r^2", "yager_most", "base_decay_0.5", "base_degree", "base_pagerank"]:
                r = s[s["estimator"] == est].iloc[0]
                ph = r["p_holm_full"]
                star = "*" if (not np.isnan(ph) and ph < 0.05) else ""
                parts.append(f"{est.replace('base_', '')}:{100 * r['mean_diff']:+.1f}{star}({r['wins']})")
            print(f"{lab:20s} H={h:.3f} | " + " ".join(parts))
    print("\nDetail for p in default range and 0.75:")
    d = t[t["estimator"].isin(["r^0.2", "r^0.25", "r^0.5", "r^0.75"]) & (t["mechanism"] != "ALL_SCENARIOS_MEAN")]
    print(d[["mechanism", "q", "metric", "estimator", "mean_estimator", "mean_harmonic", "mean_diff", "ci_lo", "ci_hi", "wilcoxon_p", "p_holm_full", "p_holm_default", "wins", "losses"]].to_string(index=False, float_format=lambda x: f"{x:.4g}"))


if __name__ == "__main__":
    main()
