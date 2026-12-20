"""Experiment 6: Empirical tightness of Theorems 1 & 2 perturbation bounds and
reach-level Signal-to-Noise Ratio (SNR) decomposition across topologies and error mechanisms.

The bounds here are retrospective (computed from the realized clean-vs-perturbed reach changes);
zero violations are an implementation sanity check. See exp6b_prospective_envelopes.py for the
per-network retrospective breakdown and observation-only (plug-in envelope) certificates, and
exp6c_snr_theory_check.py for the analytic hop-level SNR moments."""

from __future__ import annotations

import json
from pathlib import Path
import time

import igraph as ig
import numpy as np
import pandas as pd

from robust_qgc import (
    PiecewiseLinearQuantifier,
    PowerQuantifier,
    certified_pairwise_fraction,
    compute_reach_curves,
    first_order_perturbation_approx,
    global_perturbation_bound,
    local_perturbation_bound,
    missing_edges_random,
    nonresponse_reconstructed,
    qgc_from_reach,
    reach_level_snr_profile,
    spurious_edges_random,
)

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "data" / "cache" / "benchmarks"
OUT_DIR = ROOT / "results" / "exp6"
OUT_DIR.mkdir(parents=True, exist_ok=True)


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


def main() -> None:
    t0 = time.time()
    nets = [
        ("email_eu_core", "dense_social"),
        ("facebook_friends", "dense_social"),
        ("jazz_collab", "dense_social"),
        ("us_airports", "hub_spoke"),
        ("celegans_metabolic", "biological"),
        ("netscience", "sparse_collab"),
        ("interactome_yeast", "sparse_bio"),
        ("london_transport", "high_diam_infra"),
        ("euroroad", "high_diam_infra"),
    ]
    quants = [
        PowerQuantifier(0.25),
        PowerQuantifier(0.5),
        PowerQuantifier(1.0),
        PowerQuantifier(2.0),
        PowerQuantifier(4.0),
        PiecewiseLinearQuantifier(0.3, 0.8, label="yager_most"),
    ]
    mechs = [
        ("missing_edges", 0.05),
        ("missing_edges", 0.15),
        ("spurious_edges", 0.05),
        ("spurious_edges", 0.15),
        ("nonresponse_reconstructed", 0.20),
    ]

    bound_rows = []
    snr_rows = []

    for n_i, (nid, group) in enumerate(nets):
        g = _load_graph(BENCH_DIR / f"{nid}.edgelist")
        r_clean = compute_reach_curves(g)

        for m_i, (mech, q_val) in enumerate(mechs):
            rng = np.random.default_rng(6000 + n_i * 50 + m_i)
            r_perts = []
            for rep in range(10):
                if mech == "missing_edges":
                    gp = missing_edges_random(g, q_val, rng)
                elif mech == "spurious_edges":
                    gp = spurious_edges_random(g, q_val, rng)
                elif mech == "nonresponse_reconstructed":
                    gp = nonresponse_reconstructed(g, q_val, rng)
                else:
                    raise ValueError(mech)
                r_perts.append(compute_reach_curves(gp))

            # 1. Reach-level SNR profile across hops t = 1..8
            prof = reach_level_snr_profile(r_clean, r_perts, max_t=8)
            for idx_t, hop in enumerate(prof["hops"]):
                snr_rows.append({
                    "network": nid,
                    "group": group,
                    "mechanism": mech,
                    "q": q_val,
                    "hop": int(hop),
                    "mean_reach": float(prof["mean_reach"][idx_t]),
                    "signal_var": float(prof["signal_var"][idx_t]),
                    "rank_noise_var": float(prof["rank_noise_var"][idx_t]),
                    "snr": float(prof["snr"][idx_t]),
                })

            # 2. Bound tightness & certified pairwise fraction across first 5 reps
            for q in quants:
                s_c = qgc_from_reach(r_clean, q)
                actual_means, loc_means, glob_means, fo_errs, cert_fracs = [], [], [], [], []
                violations = 0
                for rp in r_perts[:5]:
                    s_p = qgc_from_reach(rp, q)
                    actual = np.abs(s_p - s_c)
                    b_loc = local_perturbation_bound(r_clean, rp, q)
                    b_glob = global_perturbation_bound(r_clean, rp, q)
                    fo = first_order_perturbation_approx(r_clean, rp, q)
                    if np.any(actual > b_loc + 1e-11) or np.any(b_loc > b_glob + 1e-11):
                        violations += 1
                    actual_means.append(float(np.mean(actual)))
                    loc_means.append(float(np.mean(b_loc)))
                    glob_means.append(float(np.mean(b_glob)))
                    fo_errs.append(float(np.mean(np.abs((s_p - s_c) - fo))))
                    cert_fracs.append(certified_pairwise_fraction(s_c, b_loc))

                m_act = float(np.mean(actual_means))
                m_loc = float(np.mean(loc_means))
                m_glob = float(np.mean(glob_means))
                bound_rows.append({
                    "network": nid,
                    "group": group,
                    "mechanism": mech,
                    "q": q_val,
                    "quantifier": q.name,
                    "mean_actual_err": m_act,
                    "mean_local_bound": m_loc,
                    "mean_global_bound": m_glob,
                    "tightness_local_ratio": m_act / (m_loc + 1e-15),
                    "tightness_global_ratio": m_act / (m_glob + 1e-15),
                    "local_vs_global_gain": m_glob / (m_loc + 1e-15),
                    "mean_first_order_err": float(np.mean(fo_errs)),
                    "certified_pair_frac": float(np.mean(cert_fracs)),
                    "bound_violations": violations,
                })

    df_b = pd.DataFrame(bound_rows)
    df_s = pd.DataFrame(snr_rows)
    df_b.to_csv(OUT_DIR / "exp6_bounds_tightness.csv", index=False)
    df_s.to_csv(OUT_DIR / "exp6_reach_snr.csv", index=False)

    print("=== EXPERIMENT 6: PERTURBATION BOUND TIGHTNESS (0 VIOLATIONS CHECK) ===")
    print("Total bound violations across all tests:", int(df_b["bound_violations"].sum()))
    print(
        df_b[df_b["q"] == 0.05]
        .groupby("quantifier")[["mean_actual_err", "mean_local_bound", "mean_global_bound", "tightness_local_ratio", "local_vs_global_gain", "certified_pair_frac"]]
        .mean()
        .to_string(float_format=lambda x: f"{x:.4f}")
    )

    print("\n=== REACH-LEVEL SNR BY HOP: DENSE SOCIAL (email_eu_core, facebook_friends) vs HIGH-DIAM (euroroad, london_transport) ===")
    for grp_name in ("dense_social", "high_diam_infra"):
        sub = df_s[(df_s["group"] == grp_name) & (df_s["hop"] <= 5) & (df_s["q"].isin([0.15, 0.20]))]
        piv = sub.pivot_table(index="mechanism", columns="hop", values="snr", aggfunc="mean")
        print(f"\n--- {grp_name} (mean SNR by hop t=1..5) ---")
        print(piv.to_string(float_format=lambda x: f"{x:8.1f}"))

    print(f"\nExperiment 6 completed in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
