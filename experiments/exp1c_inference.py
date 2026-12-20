"""Experiment 1c: selection-aware, network-level inference for the self-stability benchmark.

Re-analyses the existing Experiment 1 replicate-level artifact (results/exp1/exp1_raw.csv.gz);
no new perturbations are generated. The experimental unit is the network: replicate values are
averaged within each (network, scenario, method) before any test.

Comparisons against harmonic closeness (QGC with p = 1), for every one of the 11 scenarios and
for both J5 (top-5% Jaccard) and RBO_0.95:

* fixed exponents p in {0.1, 0.25, 0.5} (no data-driven selection; p = 0.25 is the fixed
  default also used as a baseline in the selector section),
* leave-one-network-out (LONO) selection: for each held-out network h, p is chosen from the
  10-point power grid to maximise the mean metric over the other 23 networks in the same scenario
  and metric, and the chosen p is evaluated on h only,
* oracle best-of-grid (the exponent with the highest 24-network mean, chosen on the same data as
  the test; as in the original table). Its naive Wilcoxon p-value is reported for reference only,
  together with a selection-aware max-mean sign-flip p-value.

Confirmatory hypothesis family (declared here): {fixed r^0.25, LONO-selected} x {J5, RBO} x 11
scenarios = 44 two-sided Wilcoxon signed-rank tests on 24 network-level paired differences;
Holm adjustment over these 44 tests (BH q-values reported as well). Fixed r^0.1 and r^0.5 are
secondary (Holm within their own 22-test sets); oracle numbers are exploratory.

Uncertainty: 95% percentile bootstrap CIs over networks (B = 10,000) for every mean paired
difference, and a two-level hierarchical bootstrap (networks, then replicates within network;
B = 5,000) for fixed comparators.

Outputs (results/exp1/):
  exp1c_effects_all.csv   one row per scenario x metric x comparator
  exp1c_lono_choices.csv  exponent chosen for every held-out network
  exp1c_yager_gaps.csv    r^0.1 - Yager and best-smooth - Yager gaps with CIs
  exp1c_selection_levels.json  summary of selection levels in the original analysis
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "exp1"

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
P_GRID = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
P_NAME = {p: ("linear (p=1)" if p == 1.0 else f"r^{p:g}") for p in P_GRID}
HARM = "linear (p=1)"
METRICS = ["jaccard_5", "rbo_95"]
B_NET = 10_000
B_HIER = 5_000
B_FLIP = 50_000
SEED = 20261202


def wilcoxon_p(d: np.ndarray) -> float:
    d = np.asarray(d, dtype=float)
    if np.all(np.abs(d) < 1e-12):
        return 1.0
    return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)


def boot_ci_networks(d: np.ndarray, rng: np.random.Generator, b: int = B_NET) -> tuple[float, float]:
    n = d.size
    idx = rng.integers(0, n, size=(b, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def boot_ci_hier(dmat: np.ndarray, rng: np.random.Generator, b: int = B_HIER) -> tuple[float, float]:
    """dmat: (networks, reps) paired replicate differences."""
    n, r = dmat.shape
    out = np.empty(b)
    for i in range(b):
        nets = rng.integers(0, n, size=n)
        reps = rng.integers(0, r, size=(n, r))
        out[i] = dmat[nets[:, None], reps].mean()
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(lo), float(hi)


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


def bh(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        prev = min(prev, p[i] * m / (rank + 1))
        adj[i] = prev
    return adj


def maxmean_signflip_p(dmat_np: np.ndarray, rng: np.random.Generator, b: int = B_FLIP) -> float:
    """Selection-aware test for best-of-grid: dmat_np is (networks, exponents) of paired differences
    vs harmonic. Under H0 (each network's difference vector is sign-symmetric), the statistic
    max_p mean_n d[n, p] is compared with its sign-flip distribution (whole rows flipped jointly)."""
    obs = dmat_np.mean(axis=0).max()
    n = dmat_np.shape[0]
    count = 0
    chunk = 5_000
    done = 0
    while done < b:
        bb = min(chunk, b - done)
        signs = rng.choice([-1.0, 1.0], size=(bb, n))
        stats = (signs @ dmat_np / n).max(axis=1)
        count += int(np.sum(stats >= obs - 1e-15))
        done += bb
    return (count + 1) / (b + 1)


def main() -> None:
    rng = np.random.default_rng(SEED)
    raw = pd.read_csv(RES / "exp1_raw.csv.gz")
    raw = raw[raw["domain"] != "Synthetic"].copy()
    net_mean = raw.groupby(["network", "mechanism", "q", "method"], as_index=False)[METRICS].mean()

    rows: list[dict] = []
    lono_rows: list[dict] = []
    for mech, q in SCENARIOS:
        sc_raw = raw[(raw["mechanism"] == mech) & np.isclose(raw["q"], q)]
        sc_net = net_mean[(net_mean["mechanism"] == mech) & np.isclose(net_mean["q"], q)]
        for metric in METRICS:
            piv = sc_net.pivot(index="network", columns="method", values=metric)
            nets = piv.index.to_numpy()
            grid = piv[[P_NAME[p] for p in P_GRID]].to_numpy()  # (24, 10)
            harm = piv[HARM].to_numpy()
            dgrid = grid - harm[:, None]
            rep_piv = sc_raw.pivot_table(index=["network", "rep"], columns="method", values=metric)

            def emit(label: str, d: np.ndarray, kind: str, chosen: str, extra: dict | None = None,
                     dmat: np.ndarray | None = None) -> None:
                lo, hi = boot_ci_networks(d, rng)
                rec = {
                    "mechanism": mech, "q": q, "metric": metric, "comparator": label, "kind": kind,
                    "chosen_p": chosen,
                    "mean_comp": float(np.mean(d + harm)), "mean_harm": float(np.mean(harm)),
                    "mean_diff": float(np.mean(d)), "median_diff": float(np.median(d)),
                    "ci_net_lo": lo, "ci_net_hi": hi,
                    "wins": int(np.sum(d > 1e-9)), "losses": int(np.sum(d < -1e-9)),
                    "ties": int(np.sum(np.abs(d) <= 1e-9)),
                    "p_wilcoxon": wilcoxon_p(d), "n_networks": int(d.size),
                }
                if dmat is not None:
                    hlo, hhi = boot_ci_hier(dmat, rng)
                    rec["ci_hier_lo"], rec["ci_hier_hi"] = hlo, hhi
                    rec["mean_rep_se_within_net"] = float(np.mean(dmat.std(axis=1, ddof=1) / np.sqrt(dmat.shape[1])))
                if extra:
                    rec.update(extra)
                rows.append(rec)

            # Fixed exponents
            for p in (0.1, 0.25, 0.5):
                d = piv[P_NAME[p]].to_numpy() - harm
                dm = (rep_piv[P_NAME[p]] - rep_piv[HARM]).unstack("rep").loc[nets].to_numpy()
                kind = "confirmatory" if p == 0.25 else "secondary"
                emit(f"fixed r^{p:g}", d, kind, f"{p:g}", dmat=dm)

            # Leave-one-network-out selection
            d_lono = np.empty(len(nets))
            for i, h in enumerate(nets):
                mask = np.arange(len(nets)) != i
                j = int(np.argmax(grid[mask].mean(axis=0)))
                d_lono[i] = dgrid[i, j]
                lono_rows.append({"mechanism": mech, "q": q, "metric": metric, "held_out": h,
                                  "chosen_p": P_GRID[j], "diff_vs_harm": d_lono[i]})
            chosen = pd.Series([r["chosen_p"] for r in lono_rows[-len(nets):]]).value_counts()
            emit("LONO-selected", d_lono, "confirmatory",
                 ";".join(f"{k:g}x{v}" for k, v in chosen.items()))

            # Oracle best-of-grid (selected on all 24 networks: in-sample)
            j_star = int(np.argmax(grid.mean(axis=0)))
            p_flip = maxmean_signflip_p(dgrid, rng)
            emit("oracle best-of-grid", dgrid[:, j_star], "exploratory", f"{P_GRID[j_star]:g}",
                 extra={"p_maxmean_signflip": p_flip})

    eff = pd.DataFrame(rows)
    conf = eff["kind"] == "confirmatory"
    eff["p_holm"] = np.nan
    eff["q_bh"] = np.nan
    eff.loc[conf, "p_holm"] = holm(eff.loc[conf, "p_wilcoxon"].to_numpy())
    eff.loc[conf, "q_bh"] = bh(eff.loc[conf, "p_wilcoxon"].to_numpy())
    for lab in ("fixed r^0.1", "fixed r^0.5"):
        m = eff["comparator"] == lab
        eff.loc[m, "p_holm"] = holm(eff.loc[m, "p_wilcoxon"].to_numpy())
        eff.loc[m, "q_bh"] = bh(eff.loc[m, "p_wilcoxon"].to_numpy())
    eff.to_csv(RES / "exp1c_effects_all.csv", index=False)
    pd.DataFrame(lono_rows).to_csv(RES / "exp1c_lono_choices.csv", index=False)

    # Yager gaps (J5 and RBO), network-level
    yrows = []
    for mech, q in SCENARIOS:
        sc_net = net_mean[(net_mean["mechanism"] == mech) & np.isclose(net_mean["q"], q)]
        for metric in METRICS:
            piv = sc_net.pivot(index="network", columns="method", values=metric)
            smooth = [P_NAME[p] for p in P_GRID] + ["exp(-3)", "exp(3)"]
            best = piv[smooth].mean().idxmax()
            for comp in ("r^0.1", HARM, best):
                d = (piv[comp] - piv["yager_most"]).to_numpy()
                lo, hi = boot_ci_networks(d, rng)
                yrows.append({"mechanism": mech, "q": q, "metric": metric, "comparator": comp,
                              "is_best_smooth": comp == best, "mean_gap": float(d.mean()),
                              "ci_lo": lo, "ci_hi": hi, "networks_comp_better": int(np.sum(d > 1e-9)),
                              "p_wilcoxon": wilcoxon_p(d)})
    pd.DataFrame(yrows).to_csv(RES / "exp1c_yager_gaps.csv", index=False)

    levels = {
        "original_table_selection": (
            "exp1_error_injection.py selects p* = argmax over the 10-point power grid of the 24-network "
            "mean, separately for every scenario (11) and separately for J5 and RBO, using the same "
            "network-level means that enter the Wilcoxon test (in-sample, once per scenario x metric; "
            "not per network)."
        ),
        "bold_in_table": "argmax over displayed geometric-closeness columns per row (descriptive).",
        "test_unit": "24 network-level means (10 replicates averaged within network).",
        "replicates": "10 per (network, scenario); seeds 10000 + 100*network_index + scenario_index.",
        "confirmatory_family": "fixed r^0.25 and LONO-selected vs harmonic, J5 and RBO, 11 scenarios (44 tests), Holm.",
    }
    (RES / "exp1c_selection_levels.json").write_text(json.dumps(levels, indent=2))

    pd.set_option("display.width", 250)
    cols = ["mechanism", "q", "metric", "comparator", "chosen_p", "mean_diff", "ci_net_lo", "ci_net_hi",
            "wins", "losses", "p_wilcoxon", "p_holm"]
    print(eff[cols].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    write_latex_rows(net_mean, eff)


LABELS = {
    ("missing_edges", 0.10): "Missing edges (0.10)",
    ("missing_edges", 0.20): "Missing edges (0.20)",
    ("spurious_edges", 0.10): "Spurious edges (0.10)",
    ("spurious_edges", 0.20): "Spurious edges (0.20)",
    ("degree_biased_peripheral", 0.20): r"Periph.\ miss.\ (0.20)",
    ("degree_biased_hub_fatigue", 0.20): "Hub fatigue (0.20)",
    ("nonresponse_reconstructed", 0.20): r"Non-resp.\ recon.\ (0.20)",
    ("nonresponse_reconstructed", 0.30): r"Non-resp.\ recon.\ (0.30)",
    ("nodes_missing", 0.20): "Nodes missing (0.20)",
    ("boundary_community", 0.20): r"Boundary comm.\ (0.20)",
    ("combined_noise", 0.10): "Combined (0.10/0.10)",
}


def _fmt_p(p: float) -> str:
    if p >= 0.995:
        return "1.00"
    if p >= 0.01:
        return f"{p:.2f}"
    if p >= 0.001:
        return f"{p:.3f}"
    e = int(np.floor(np.log10(p)))
    return f"{p / 10 ** e:.0f}{{\\times}}10^{{{e}}}"


def write_latex_rows(net_mean: pd.DataFrame, eff: pd.DataFrame) -> None:
    """Emit the LaTeX body rows of tab:exp1_main and tab:exp1_inference from the artifacts."""
    cols = ["r^0.1", "r^0.25", "r^0.5", HARM, "r^2", "yager_most", "base_wf_closeness", "base_decay_0.5"]
    geo = ["r^0.1", "r^0.25", "r^0.5", HARM, "r^2", "yager_most", "base_wf_closeness", "base_decay_0.5"]
    lines = []
    for metric in METRICS:
        for (mech, q), lab in LABELS.items():
            sub = net_mean[(net_mean["mechanism"] == mech) & np.isclose(net_mean["q"], q)]
            means = sub.groupby("method")[metric].mean()
            best = max(geo, key=lambda c: means[c])
            cells = [f"\\textbf{{{means[c]:.3f}}}" if c == best else f"{means[c]:.3f}" for c in cols]
            orc = eff[(eff.mechanism == mech) & np.isclose(eff.q, q) & (eff.metric == metric)
                      & (eff.comparator == "oracle best-of-grid")].iloc[0]
            lines.append(f"{lab:28s} & " + " & ".join(cells) + f" & {float(orc.chosen_p):g} \\\\")
        lines.append("% ---")
    (RES / "exp1c_table_main_rows.tex").write_text("\n".join(lines) + "\n")

    def cell(r: pd.Series) -> str:
        return (f"${100 * r.mean_diff:+.1f}$ [{100 * r.ci_net_lo:.1f}, {100 * r.ci_net_hi:.1f}]"
                f" (${_fmt_p(r.p_holm)}$)")

    lines = []
    for (mech, q), lab in LABELS.items():
        parts = [f"{lab:28s}"]
        for metric in METRICS:
            sel = eff[(eff.mechanism == mech) & np.isclose(eff.q, q) & (eff.metric == metric)]
            fx = sel[sel.comparator == "fixed r^0.25"].iloc[0]
            lo = sel[sel.comparator == "LONO-selected"].iloc[0]
            parts += [cell(fx), cell(lo), f"{lo.wins}/{lo.losses}"]
        orc = eff[(eff.mechanism == mech) & np.isclose(eff.q, q) & (eff.metric == "jaccard_5")
                  & (eff.comparator == "oracle best-of-grid")].iloc[0]
        parts.append(f"${_fmt_p(orc.p_wilcoxon)}$ / ${_fmt_p(orc.p_maxmean_signflip)}$")
        lines.append(" & ".join(parts) + " \\\\")
    (RES / "exp1c_table_inference_rows.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
