"""Analysis of the revised Experiment 5 (selector) artifacts.

Inputs: results/exp5/exp5r_candidates.csv, results/exp5/exp5r_misspec.csv (from
exp5_selector_revision.py). Outputs (results/exp5/):

  exp5r_table_main.csv       per-setting means (network-averaged) for every strategy, gap recovery,
                             absolute gains (self-stability estimand, B = 6, six-candidate grid)
  exp5r_paired.csv           network-level paired differences, 95% bootstrap-over-networks CIs,
                             Wilcoxon signed-rank p-values (Holm-adjusted within metric x comparison)
  exp5r_target.csv           fixed-target recovery of the clean harmonic ranking C_harm(G)
  exp5r_tracking.csv         Martin-style estimator tracking of true clean-to-observed agreement
  exp5r_B_grid.csv           sensitivity to number of draws B and to candidate-grid resolution
  exp5r_misspec_summary.csv  wrong-rate / wrong-mechanism / mixed-mechanism sensitivity
  exp5r_static_heldout.csv   static lookup learned on held-out domains / networks
  exp5r_diameter.csv         non-response (q = 0.2) stratified by diameter

Run: OPENBLAS_NUM_THREADS=1 uv run python experiments/exp5_selector_analysis.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wilcoxon

from robust_qgc import MECHANISM_RULE_DEFAULT_P

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(os.environ.get("EXP5_DIR", ROOT / "results" / "exp5"))
BENCH_DIR = ROOT / "data" / "cache" / "benchmarks"

STD_GRID = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
COARSE_GRID = (0.25, 1.0, 4.0)
FINE_GRID = (0.1, 0.15, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
ORIG_SETTINGS = [
    ("missing_edges", 0.20), ("spurious_edges", 0.20), ("degree_biased_hub_fatigue", 0.20),
    ("nonresponse_reconstructed", 0.20), ("nonresponse_reconstructed", 0.30), ("nodes_missing", 0.20),
    ("boundary_community", 0.20), ("combined_noise", 0.10),
]
MIXED_SETTINGS = [("mixed_missing_hub", 0.20), ("mixed_nonresp_spurious", 0.20)]
ALL_SETTINGS = ORIG_SETTINGS + MIXED_SETTINGS
KEYS = ["network", "scenario", "q", "trial"]
N_BOOT_CI = 10000
SEED_CI = 20261202


def _sel(df: pd.DataFrame, score: str, grid=STD_GRID) -> pd.DataFrame:
    """Per-observation selected candidate row: argmax of `score` over `grid`, ties -> smallest p."""
    d = df[df["p"].isin(grid)].sort_values(KEYS + ["p"])
    idx = d.groupby(KEYS, sort=False)[score].idxmax()
    return d.loc[idx.values]


def _fixed(df: pd.DataFrame, p: float) -> pd.DataFrame:
    return df[np.isclose(df["p"], p)]


def _net_mean(rows: pd.DataFrame, col: str) -> pd.Series:
    return rows.groupby(["network", "scenario", "q"])[col].mean()


def _oracle_fixed(df: pd.DataFrame, col: str, grid=STD_GRID) -> pd.Series:
    """Best fixed candidate per (network, setting), chosen on the same evaluation trials
    (in-sample best-of-grid) with the same evaluation metric `col`."""
    d = df[df["p"].isin(grid)]
    m = d.groupby(["network", "scenario", "q", "p"])[col].mean()
    return m.groupby(level=[0, 1, 2]).max()


def _oracle_obs(df: pd.DataFrame, col: str, grid=STD_GRID) -> pd.Series:
    """Best candidate per individual observation (per-observation oracle)."""
    d = df[df["p"].isin(grid)]
    m = d.groupby(KEYS)[col].max()
    return m.groupby(level=[0, 1, 2]).mean()


def _boot_ci(x: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, x.size, size=(N_BOOT_CI, x.size))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _wilcoxon_p(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    if np.allclose(x, 0.0):
        return 1.0
    return float(wilcoxon(x, zero_method="wilcox", alternative="two-sided").pvalue)


def _holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    m = p.size
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def _setting_rows(df: pd.DataFrame, scen: str, q: float) -> pd.DataFrame:
    return df[(df["scenario"] == scen) & np.isclose(df["q"], q)]


def strategy_scores(d: pd.DataFrame, metric: str, scen: str) -> dict[str, pd.Series]:
    """Network-level (mean over 5 observations) scores of every strategy for one setting.

    metric in {"self_rbo", "self_j5", "tgt_rbo", "tgt_j5"}.
    """
    out = {
        "harmonic": _net_mean(_fixed(d, 1.0), metric),
        "fixed_r025": _net_mean(_fixed(d, 0.25), metric),
        "fixed_r05": _net_mean(_fixed(d, 0.5), metric),
        "fixed_r2": _net_mean(_fixed(d, 2.0), metric),
        "bootstrap": _net_mean(_sel(d, "est_self_rbo_B6"), metric),
        "bootstrap_B20": _net_mean(_sel(d, "est_self_rbo_B20"), metric),
        "bootstrap_kendall": _net_mean(_sel(d, "est_self_kendall_B6"), metric),
        "plugin_target": _net_mean(_sel(d, "est_harmonic_rbo_B6"), metric),
        "oracle_fixed": _oracle_fixed(d, metric),
        "oracle_obs": _oracle_obs(d, metric),
    }
    if scen in MECHANISM_RULE_DEFAULT_P:
        out["static_rule"] = _net_mean(_fixed(d, MECHANISM_RULE_DEFAULT_P[scen]), metric)
    return out


def main() -> None:
    cand = pd.read_csv(OUT_DIR / "exp5r_candidates.csv")
    mis_path = OUT_DIR / "exp5r_misspec.csv"
    mis = pd.read_csv(mis_path) if mis_path.exists() else pd.DataFrame()
    meta = pd.DataFrame(json.load(open(BENCH_DIR / "metadata.json"))).rename(columns={"id": "network"})
    rng = np.random.default_rng(SEED_CI)
    n_nets = cand["network"].nunique()
    print(f"networks: {n_nets}")

    # ---------------- 1. main table (self-stability estimand) ----------------
    main_rows = []
    paired_rows = []
    target_rows = []
    for scen, q in ALL_SETTINGS:
        d = _setting_rows(cand, scen, q)
        if d.empty:
            continue
        rec = {"scenario": scen, "q": q, "n_networks": d["network"].nunique()}
        for metric, tag in (("self_rbo", "rbo"), ("self_j5", "j5")):
            sc = strategy_scores(d, metric, scen)
            for k, v in sc.items():
                rec[f"{k}_{tag}"] = float(v.mean())
        sel = _sel(d, "est_self_rbo_B6")
        rec["mean_p_hat"] = float(sel["p"].mean())
        rec["median_p_hat"] = float(sel["p"].median())
        rec["gap_rec_rbo_pct"] = 100 * (rec["bootstrap_rbo"] - rec["harmonic_rbo"]) / (rec["oracle_fixed_rbo"] - rec["harmonic_rbo"])
        rec["gap_rec_j5_pct"] = 100 * (rec["bootstrap_j5"] - rec["harmonic_j5"]) / (rec["oracle_fixed_j5"] - rec["harmonic_j5"])
        rec["abs_gain_rbo_pp"] = 100 * (rec["bootstrap_rbo"] - rec["harmonic_rbo"])
        rec["oracle_gap_rbo_pp"] = 100 * (rec["oracle_fixed_rbo"] - rec["harmonic_rbo"])
        rec["abs_gain_j5_pp"] = 100 * (rec["bootstrap_j5"] - rec["harmonic_j5"])
        # per-network ratio (reported only as a robustness check; undefined when the oracle gap is 0)
        scr = strategy_scores(d, "self_rbo", scen)
        gap = scr["oracle_fixed"] - scr["harmonic"]
        ok = gap > 1e-9
        rec["gap_rec_rbo_median_per_network_pct"] = float(100 * np.median(((scr["bootstrap"] - scr["harmonic"]) / gap)[ok]))
        rec["n_networks_boot_gt_oracle_fixed_rbo"] = int((scr["bootstrap"] > scr["oracle_fixed"] + 1e-12).sum())
        main_rows.append(rec)

        # ---------------- 2. paired network-level differences ----------------
        for metric, tag in (("self_rbo", "rbo"), ("self_j5", "j5"), ("tgt_rbo", "tgt_rbo"), ("tgt_j5", "tgt_j5")):
            sc = strategy_scores(d, metric, scen)
            comps = [("bootstrap", b) for b in ("harmonic", "fixed_r025", "static_rule", "bootstrap_B20", "bootstrap_kendall")]
            comps.append(("bootstrap_B20", "harmonic"))
            if metric.startswith("tgt"):
                comps = [("bootstrap", b) for b in ("harmonic", "fixed_r025", "plugin_target")]
                comps.append(("plugin_target", "harmonic"))
            for lhs, base in comps:
                if base not in sc:
                    continue
                diff = (sc[lhs] - sc[base]).values
                lo, hi = _boot_ci(diff, rng)
                paired_rows.append({
                    "scenario": scen, "q": q, "metric": tag, "comparison": f"{lhs} - {base}",
                    "mean_diff": float(diff.mean()), "ci_lo": lo, "ci_hi": hi,
                    "median_diff": float(np.median(diff)),
                    "wins": int((diff > 1e-12).sum()), "ties": int((np.abs(diff) <= 1e-12).sum()),
                    "losses": int((diff < -1e-12).sum()), "wilcoxon_p": _wilcoxon_p(diff),
                    "n_networks": diff.size,
                })

        # ---------------- 3. fixed-target recovery ----------------
        trec = {"scenario": scen, "q": q}
        for metric, tag in (("tgt_rbo", "rbo"), ("tgt_j5", "j5")):
            sc = strategy_scores(d, metric, scen)
            for k in ("harmonic", "fixed_r025", "fixed_r05", "bootstrap", "plugin_target", "oracle_fixed"):
                trec[f"{k}_{tag}"] = float(sc[k].mean())
        sel_t = _sel(d, "est_harmonic_rbo_B6")
        trec["plugin_target_mean_p"] = float(sel_t["p"].mean())
        target_rows.append(trec)

    main_df = pd.DataFrame(main_rows)
    paired = pd.DataFrame(paired_rows)
    paired["wilcoxon_p_holm"] = np.nan
    for (metric, comp), idx in paired.groupby(["metric", "comparison"]).groups.items():
        orig_idx = [i for i in idx if (paired.loc[i, "scenario"], paired.loc[i, "q"]) in
                    {(s, q) for s, q in ORIG_SETTINGS}]
        mix_idx = [i for i in idx if i not in orig_idx]
        for group in (orig_idx, mix_idx):
            if group:
                paired.loc[group, "wilcoxon_p_holm"] = _holm(paired.loc[group, "wilcoxon_p"].values)
    target_df = pd.DataFrame(target_rows)
    main_df.to_csv(OUT_DIR / "exp5r_table_main.csv", index=False)
    paired.to_csv(OUT_DIR / "exp5r_paired.csv", index=False)
    target_df.to_csv(OUT_DIR / "exp5r_target.csv", index=False)

    # ---------------- 4. Martin-style estimator tracking (L02 / repeated corruption) ----------------
    track_rows = []
    for scen, q in ALL_SETTINGS:
        d = _setting_rows(cand, scen, q)
        if d.empty:
            continue
        g = d.groupby(["network", "p"])
        for est_col, true_col, label in (
            ("est_self_rbo_B20", "self_rbo", "RBO (selector metric)"),
            ("est_self_kendall_B20", "self_kendall", "Kendall tau-b (Martin default)"),
            ("est_self_rbo_B6", "self_rbo", "RBO, B=6"),
        ):
            m = g[[est_col, true_col]].mean().reset_index()
            err = m[est_col] - m[true_col]
            within = []
            argmax_agree = []
            regret = []
            for net, mm in m.groupby("network"):
                mm_std = mm[mm["p"].isin(STD_GRID)].sort_values("p")
                if mm_std[true_col].nunique() > 1 and mm_std[est_col].nunique() > 1:
                    within.append(spearmanr(mm_std[est_col], mm_std[true_col]).statistic)
                i_est = mm_std[est_col].values.argmax()
                i_true = mm_std[true_col].values.argmax()
                argmax_agree.append(i_est == i_true)
                regret.append(mm_std[true_col].values[i_true] - mm_std[true_col].values[i_est])
            track_rows.append({
                "scenario": scen, "q": q, "estimator": label,
                "bias_mean": float(err.mean()), "mae": float(err.abs().mean()),
                "pearson_r_all": float(pearsonr(m[est_col], m[true_col]).statistic),
                "spearman_within_median": float(np.nanmedian(within)) if within else np.nan,
                "argmax_agree_frac": float(np.mean(argmax_agree)),
                "regret_mean": float(np.mean(regret)),
                "bias_p025": float(err[np.isclose(m["p"], 0.25)].mean()),
                "bias_p1": float(err[np.isclose(m["p"], 1.0)].mean()),
                "bias_p4": float(err[np.isclose(m["p"], 4.0)].mean()),
            })
    track = pd.DataFrame(track_rows)
    track.to_csv(OUT_DIR / "exp5r_tracking.csv", index=False)

    # ---------------- 5. B and grid sensitivity ----------------
    bg_rows = []
    for scen, q in ALL_SETTINGS:
        d = _setting_rows(cand, scen, q)
        if d.empty:
            continue
        ref_sel = _sel(d, "est_self_rbo_B20").set_index(KEYS)["p"]
        for grid_name, grid in (("coarse3", COARSE_GRID), ("standard6", STD_GRID), ("fine11", FINE_GRID)):
            orc = _oracle_fixed(d, "self_rbo", grid).mean()
            harm = _net_mean(_fixed(d, 1.0), "self_rbo").mean()
            ref_g = _sel(d, "est_self_rbo_B20", grid).set_index(KEYS)["p"]
            for b in (3, 6, 10, 20):
                s = _sel(d, f"est_self_rbo_B{b}", grid)
                val = _net_mean(s, "self_rbo").mean()
                bg_rows.append({
                    "scenario": scen, "q": q, "grid": grid_name, "B": b,
                    "bootstrap_rbo": float(val), "bootstrap_j5": float(_net_mean(s, "self_j5").mean()),
                    "mean_p_hat": float(s["p"].mean()),
                    "oracle_fixed_rbo_grid": float(orc), "harmonic_rbo": float(harm),
                    "gap_rec_pct": float(100 * (val - harm) / (orc - harm)),
                    "agree_with_B20_same_grid": float((s.set_index(KEYS)["p"] == ref_g.loc[s.set_index(KEYS).index]).mean()),
                })
        del ref_sel
    bg = pd.DataFrame(bg_rows)
    bg.to_csv(OUT_DIR / "exp5r_B_grid.csv", index=False)

    # ---------------- 6. misspecification ----------------
    if not mis.empty:
        nets_m = sorted(mis["network"].unique())
        base = cand[cand["network"].isin(nets_m)]
        truth_cols = base[KEYS + ["p", "self_rbo", "self_j5", "tgt_rbo"]]
        mis_rows = []
        for scen, q in ALL_SETTINGS:
            d = _setting_rows(base, scen, q)
            if d.empty:
                continue
            correct = _sel(d, "est_self_rbo_B6")
            c_net = _net_mean(correct, "self_rbo")
            harm_net = _net_mean(_fixed(d, 1.0), "self_rbo")
            r025_net = _net_mean(_fixed(d, 0.25), "self_rbo")
            orc_net = _oracle_fixed(d, "self_rbo")
            label_correct = "correct" if not scen.startswith("mixed") else "correct (mixture)"
            mis_rows.append({"scenario": scen, "q": q, "config": label_correct, "assumed": "",
                             "self_rbo": float(c_net.mean()), "tgt_rbo": float(_net_mean(correct, "tgt_rbo").mean()),
                             "mean_p_hat": float(correct["p"].mean()),
                             "diff_vs_correct_pp": 0.0, "ci_lo_pp": 0.0, "ci_hi_pp": 0.0,
                             "diff_vs_harmonic_pp": float(100 * (c_net - harm_net).mean()),
                             "diff_vs_r025_pp": float(100 * (c_net - r025_net).mean()),
                             "harmonic_rbo": float(harm_net.mean()), "r025_rbo": float(r025_net.mean()),
                             "oracle_fixed_rbo": float(orc_net.mean()),
                             "n_networks": len(nets_m)})
            ms = mis[(mis["scenario"] == scen) & np.isclose(mis["q"], q)]
            configs = list(dict.fromkeys(ms["config"]))
            pooled_parts = []
            for cfg in configs:
                mc = ms[ms["config"] == cfg].merge(truth_cols, on=KEYS + ["p"])
                s = _sel(mc, "est_self_rbo_B6")
                s_net = _net_mean(s, "self_rbo")
                diff = (s_net - c_net.loc[s_net.index]).values
                lo, hi = _boot_ci(diff, rng)
                mis_rows.append({"scenario": scen, "q": q, "config": cfg,
                                 "assumed": (mc["assumed_spec"].iloc[0] if "+" in mc["assumed_spec"].iloc[0]
                                             else f"{mc['assumed_spec'].iloc[0]}@{mc['assumed_q'].iloc[0]:g}"),
                                 "self_rbo": float(s_net.mean()), "tgt_rbo": float(_net_mean(s, "tgt_rbo").mean()),
                                 "mean_p_hat": float(s["p"].mean()),
                                 "diff_vs_correct_pp": float(100 * diff.mean()), "ci_lo_pp": 100 * lo, "ci_hi_pp": 100 * hi,
                                 "diff_vs_harmonic_pp": float(100 * (s_net - harm_net.loc[s_net.index]).mean()),
                                 "diff_vs_r025_pp": float(100 * (s_net - r025_net.loc[s_net.index]).mean()),
                                 "harmonic_rbo": float(harm_net.mean()), "r025_rbo": float(r025_net.mean()),
                                 "oracle_fixed_rbo": float(orc_net.mean()),
                                 "n_networks": int(s_net.size)})
                if cfg.startswith("wrongmech:") or (
                    cfg == "component:nonresponse_reconstructed" and np.isclose(mc["assumed_q"].iloc[0], 0.20)
                ):
                    pooled_parts.append(mc[KEYS + ["p", "est_self_rbo_B6"]])
            # mechanism-pooled selector: average the B=6 estimate over the assumed family
            # (uses the correctly specified draws for the family member equal to the truth, if any)
            fam = ("missing_edges", "spurious_edges", "degree_biased_hub_fatigue",
                   "nonresponse_reconstructed", "nodes_missing")
            if scen in fam:
                pooled_parts.append(d[KEYS + ["p", "est_self_rbo_B6"]])
            if len(pooled_parts) >= 4:
                pp = pd.concat(pooled_parts).groupby(KEYS + ["p"])["est_self_rbo_B6"].mean().reset_index()
                pp = pp.merge(truth_cols, on=KEYS + ["p"])
                s = _sel(pp, "est_self_rbo_B6")
                s_net = _net_mean(s, "self_rbo")
                diff = (s_net - c_net.loc[s_net.index]).values
                lo, hi = _boot_ci(diff, rng)
                mis_rows.append({"scenario": scen, "q": q, "config": "pooled_family",
                                 "assumed": f"mean over {len(pooled_parts)} mechanisms",
                                 "self_rbo": float(s_net.mean()), "tgt_rbo": float(_net_mean(s, "tgt_rbo").mean()),
                                 "mean_p_hat": float(s["p"].mean()),
                                 "diff_vs_correct_pp": float(100 * diff.mean()), "ci_lo_pp": 100 * lo, "ci_hi_pp": 100 * hi,
                                 "diff_vs_harmonic_pp": float(100 * (s_net - harm_net.loc[s_net.index]).mean()),
                                 "diff_vs_r025_pp": float(100 * (s_net - r025_net.loc[s_net.index]).mean()),
                                 "harmonic_rbo": float(harm_net.mean()), "r025_rbo": float(r025_net.mean()),
                                 "oracle_fixed_rbo": float(orc_net.mean()),
                                 "n_networks": int(s_net.size)})
        pd.DataFrame(mis_rows).to_csv(OUT_DIR / "exp5r_misspec_summary.csv", index=False)

    # ---------------- 7. static lookup learned on held-out domains / networks ----------------
    st_rows = []
    for scen, q in ORIG_SETTINGS:
        d = _setting_rows(cand, scen, q)
        if d.empty:
            continue
        net_p = d[d["p"].isin(STD_GRID)].groupby(["network", "domain", "p"])["self_rbo"].mean().reset_index()
        boot_net = _net_mean(_sel(d, "est_self_rbo_B6"), "self_rbo").droplevel([1, 2])
        for scheme, key in (("leave-one-domain-out", "domain"), ("leave-one-network-out", "network")):
            vals = {}
            chosen = []
            for held in net_p[key].unique():
                train = net_p[net_p[key] != held]
                p_star = train.groupby("p")["self_rbo"].mean().idxmax()
                chosen.append(p_star)
                test = net_p[(net_p[key] == held) & np.isclose(net_p["p"], p_star)]
                for _, r in test.iterrows():
                    vals[r["network"]] = r["self_rbo"]
            s = pd.Series(vals)
            diff = (boot_net.loc[s.index] - s).values
            lo, hi = _boot_ci(diff, rng)
            st_rows.append({"scenario": scen, "q": q, "scheme": scheme,
                            "learned_static_rbo": float(s.mean()), "bootstrap_rbo": float(boot_net.loc[s.index].mean()),
                            "diff_boot_minus_static_pp": float(100 * diff.mean()), "ci_lo_pp": 100 * lo, "ci_hi_pp": 100 * hi,
                            "wilcoxon_p": _wilcoxon_p(diff),
                            "p_chosen_values": ",".join(f"{v:g}" for v in sorted(set(chosen)))})
    pd.DataFrame(st_rows).to_csv(OUT_DIR / "exp5r_static_heldout.csv", index=False)

    # ---------------- 8. diameter stratification (non-response, q = 0.2) ----------------
    d = _setting_rows(cand, "nonresponse_reconstructed", 0.20).merge(meta[["network", "diameter"]], on="network")
    d["regime"] = np.where(d["diameter"] <= 8, "D<=8", "D>8")
    dia_rows = []
    for reg, dd in d.groupby("regime"):
        sel = _sel(dd, "est_self_rbo_B6")
        rec = {"regime": reg, "n_networks": dd["network"].nunique(), "mean_p_hat": float(sel["p"].mean())}
        for metric, tag in (("self_j5", "j5"), ("self_rbo", "rbo"), ("tgt_rbo", "tgt_rbo")):
            rec[f"bootstrap_{tag}"] = float(_net_mean(sel, metric).mean())
            for p, nm in ((1.0, "harmonic"), (0.25, "r025"), (2.0, "r2")):
                rec[f"{nm}_{tag}"] = float(_net_mean(_fixed(dd, p), metric).mean())
            rec[f"oracle_fixed_{tag}"] = float(_oracle_fixed(dd, metric).mean())
        dia_rows.append(rec)
    pd.DataFrame(dia_rows).to_csv(OUT_DIR / "exp5r_diameter.csv", index=False)

    # ---------------- 9. figure data: levels with bootstrap-over-networks CIs ----------------
    fig_rows = []
    for scen, q in ALL_SETTINGS:
        d = _setting_rows(cand, scen, q)
        if d.empty:
            continue
        p_hat = float(_sel(d, "est_self_rbo_B6")["p"].mean())
        for metric in ("self_rbo", "self_j5", "tgt_rbo", "tgt_j5"):
            sc = strategy_scores(d, metric, scen)
            for strat in ("harmonic", "fixed_r025", "static_rule", "bootstrap", "plugin_target", "oracle_fixed"):
                if strat not in sc:
                    continue
                v = sc[strat].values
                lo, hi = _boot_ci(v, rng)
                fig_rows.append({"scenario": scen, "q": q, "estimand": metric, "strategy": strat,
                                 "mean": float(v.mean()), "ci_lo": lo, "ci_hi": hi, "mean_p_hat": p_hat})
    pd.DataFrame(fig_rows).to_csv(OUT_DIR / "exp5r_fig6.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    fmt = lambda x: f"{x:.4f}"  # noqa: E731
    print("\n=== Main (self-stability, B=6, six candidates) ===")
    print(main_df.to_string(float_format=fmt))
    print("\n=== Paired differences ===")
    print(paired.to_string(float_format=fmt))
    print("\n=== Fixed target ===")
    print(target_df.to_string(float_format=fmt))
    print("\n=== Tracking ===")
    print(track.to_string(float_format=fmt))


if __name__ == "__main__":
    main()
