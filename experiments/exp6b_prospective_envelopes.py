"""Experiment 6b: retrospective vs. prospective perturbation certificates (revision item R03).

Retrospective (a posteriori) analysis
-------------------------------------
Re-creates the exact observed graphs of exp6 (same seeds) and breaks the localized bound of
Theorem 2 down by network and mechanism, with node-level zero-change / zero-bound counts and
the fraction of nodes for which the bound equals the realized change (by construction under
monotone edits; see Remark on attainability).

Prospective (observation-only) analysis
---------------------------------------
A practitioner sees only G_obs and an assumed mechanism + rate. Reference graph = G_obs,
target = unknown G_clean. Envelopes e_v(t) for |r_clean_v(t) - r_obs_v(t)| are built from
B re-perturbations of G_obs with the assumed mechanism, count-matched to the assumed rate
(missing: delete round(q/(1-q) m_obs) edges; spurious: add round(q/(1+q) m_obs) non-edges;
non-response: rate q). Variants: per-node/per-hop quantile level in {0.9, 1.0}, inflation in
{1, 2}; plus a deterministic edit-budget envelope (hop 1: min(1, k/N), hops >= 2: trivial).
The resulting bound B^env (localized modulus at r_obs) is evaluated against the true change:
hop-level / node-level / score-level coverage, tightness, certified-pair rate, and the rate of
false certificates (certified obs pairs whose clean order differs).

Outputs (results/exp6/):
  exp6b_retrospective_by_network.csv, exp6b_prospective_envelopes.csv, exp6b_hop_coverage.csv
Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 QGC_WORKERS=2 uv run python experiments/exp6b_prospective_envelopes.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import time

import igraph as ig
import numpy as np
import pandas as pd

from robust_qgc import (
    PiecewiseLinearQuantifier,
    PowerQuantifier,
    certified_pair_errors,
    compute_reach_curves,
    edit_budget_hop1_envelope,
    envelope_local_bound,
    global_perturbation_bound,
    local_perturbation_bound,
    missing_edges_random,
    nonresponse_reconstructed,
    plugin_reach_envelope,
    qgc_from_reach,
    spurious_edges_random,
)
from robust_qgc.bounds import pad_reach

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "data" / "cache" / "benchmarks"
OUT_DIR = ROOT / "results" / "exp6"

N_OBS = 5  # observed replicates per setting (identical to the first 5 exp6 replicates)
N_RESAMPLE = 20  # re-perturbations of each observed graph
TOL = 1e-12

NETS = [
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
MECHS = [
    ("missing_edges", 0.05),
    ("missing_edges", 0.15),
    ("spurious_edges", 0.05),
    ("spurious_edges", 0.15),
    ("nonresponse_reconstructed", 0.20),
]
QUANTS = [
    PowerQuantifier(0.25),
    PowerQuantifier(0.5),
    PowerQuantifier(1.0),
    PowerQuantifier(2.0),
    PowerQuantifier(4.0),
    PiecewiseLinearQuantifier(0.3, 0.8, label="yager_most"),
]
PLUGIN_VARIANTS = [(0.9, 1.0), (1.0, 1.0), (0.9, 2.0), (1.0, 2.0)]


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


def _perturb(g: ig.Graph, mech: str, q: float, rng: np.random.Generator) -> ig.Graph:
    if mech == "missing_edges":
        return missing_edges_random(g, q, rng)
    if mech == "spurious_edges":
        return spurious_edges_random(g, q, rng)
    if mech == "nonresponse_reconstructed":
        return nonresponse_reconstructed(g, q, rng)
    raise ValueError(mech)


def _replay_rate(mech: str, q: float) -> float:
    """Rate applied to G_obs so that the number of edits matches the assumed clean->obs count."""
    if mech == "missing_edges":
        return q / (1.0 - q)
    if mech == "spurious_edges":
        return q / (1.0 + q)
    return q


def _edit_count(g_clean: ig.Graph, g_obs: ig.Graph) -> int:
    a = {tuple(sorted(e)) for e in g_clean.get_edgelist()}
    b = {tuple(sorted(e)) for e in g_obs.get_edgelist()}
    return len(a ^ b)


def _score_metrics(actual_signed: np.ndarray, bound: np.ndarray) -> dict[str, float]:
    a = np.abs(actual_signed)
    zero_change = a <= TOL
    zero_bound = bound <= TOL
    pos = bound > TOL
    ratios = a[pos] / bound[pos]
    return {
        "score_coverage": float(np.mean(a <= bound + TOL)),
        "mean_abs_change": float(a.mean()),
        "mean_bound": float(bound.mean()),
        "tightness_ratio_of_means": float(a.mean() / bound.mean()) if bound.mean() > 0 else np.nan,
        "median_node_ratio": float(np.median(ratios)) if ratios.size else np.nan,
        "frac_zero_change": float(zero_change.mean()),
        "frac_zero_bound": float(zero_bound.mean()),
        "frac_zero_bound_with_change": float((zero_bound & ~zero_change).mean()),
        "frac_bound_ge_trivial": float(np.mean(bound >= 1.0 - 1e-9)),
    }


def run_setting(args: tuple[int, str, str, int, str, float]) -> tuple[list[dict], list[dict], list[dict]]:
    n_i, nid, group, m_i, mech, q_val = args
    g = _load_graph(BENCH_DIR / f"{nid}.edgelist")
    n = g.vcount()
    N = n - 1
    r_clean = compute_reach_curves(g)
    s_clean = {qq.name: qgc_from_reach(r_clean, qq) for qq in QUANTS}

    rng_obs = np.random.default_rng(6000 + n_i * 50 + m_i)  # same stream as exp6
    obs_graphs = [_perturb(g, mech, q_val, rng_obs) for _ in range(N_OBS)]

    retro_acc: dict[str, list[dict]] = {qq.name: [] for qq in QUANTS}
    pros_acc: dict[tuple[str, str], list[dict]] = {}
    hop_acc: dict[str, list[dict]] = {}

    for j, g_obs in enumerate(obs_graphs):
        r_obs = compute_reach_curves(g_obs)
        k_edits = _edit_count(g, g_obs)
        width_true = max(r_clean.shape[1], r_obs.shape[1])
        rc_w, ro_w = pad_reach(r_clean, width_true), pad_reach(r_obs, width_true)
        delta_true = rc_w - ro_w  # obs -> clean change (obs is the reference)

        # ---------------- retrospective (clean reference, as in exp6 / the paper) ----------
        d_signed = -delta_true  # clean -> obs
        mixed = np.any(d_signed > TOL, axis=1) & np.any(d_signed < -TOL, axis=1)
        no_hop_change = np.all(np.abs(d_signed) <= TOL, axis=1)
        for qq in QUANTS:
            s_o = qgc_from_reach(r_obs, qq)
            diff = s_o - s_clean[qq.name]
            b_loc = local_perturbation_bound(r_clean, r_obs, qq)
            b_glob = global_perturbation_bound(r_clean, r_obs, qq)
            met = _score_metrics(diff, b_loc)
            ce = certified_pair_errors(s_clean[qq.name], b_loc, s_o)
            retro_acc[qq.name].append({
                **met,
                "mean_global_bound": float(b_glob.mean()),
                "local_vs_global_gain": float(b_glob.mean() / b_loc.mean()) if b_loc.mean() > 0 else np.nan,
                "frac_bound_equals_change": float(np.mean(np.abs(b_loc - np.abs(diff)) <= 1e-12)),
                "frac_mixed_sign_nodes": float(mixed.mean()),
                "frac_no_reach_change": float(no_hop_change.mean()),
                "certified_pair_frac": ce["certified"] / max(1.0, ce["strict_pairs"]),
                "false_certified": ce["false_certified"],
                "preserved_pair_frac": ce["preserved"] / max(1.0, ce["strict_pairs"]),
                "bound_violations": int(np.sum(np.abs(diff) > b_loc + 1e-11)),
            })

        # ---------------- prospective (observed reference) --------------------------------
        rng_env = np.random.default_rng(76000 + n_i * 1000 + m_i * 10 + j)
        rate = _replay_rate(mech, q_val)
        r_res = [compute_reach_curves(_perturb(g_obs, mech, rate, rng_env)) for _ in range(N_RESAMPLE)]

        envs: dict[str, np.ndarray] = {}
        for level, infl in PLUGIN_VARIANTS:
            envs[f"plugin_q{level:g}_x{infl:g}"] = plugin_reach_envelope(r_obs, r_res, level=level, inflation=infl)
        envs["deterministic_budget"] = edit_budget_hop1_envelope(r_obs, k_edits)
        envs["retrospective_oracle"] = np.abs(delta_true)

        for vname, env in envs.items():
            w = max(width_true, env.shape[1])
            e_w = pad_reach(env, w)
            dt = np.abs(pad_reach(rc_w, w) - pad_reach(ro_w, w))
            cov = dt <= e_w + TOL
            hop_acc.setdefault(vname, []).append({
                "hop_coverage": float(cov.mean()),
                "hop1_coverage": float(cov[:, 0].mean()),
                "hop2_coverage": float(cov[:, 1].mean()) if w > 1 else np.nan,
                "node_allhop_coverage": float(cov.all(axis=1).mean()),
                "frac_zero_envelope_nodes": float(np.all(e_w <= TOL, axis=1).mean()),
                "frac_zero_true_change_nodes": float(np.all(dt <= TOL, axis=1).mean()),
                "edit_count": k_edits,
            })
            for qq in QUANTS:
                s_o = qgc_from_reach(r_obs, qq)
                diff = s_clean[qq.name] - s_o
                b = envelope_local_bound(r_obs, env, qq)
                met = _score_metrics(diff, b)
                ce = certified_pair_errors(s_o, b, s_clean[qq.name])
                pros_acc.setdefault((vname, qq.name), []).append({
                    **met,
                    "certified_pair_frac": ce["certified"] / max(1.0, ce["strict_pairs"]),
                    "false_cert_rate": ce["false_certified"] / ce["certified"] if ce["certified"] > 0 else 0.0,
                    "false_certified": ce["false_certified"],
                    "preserved_pair_frac": ce["preserved"] / max(1.0, ce["strict_pairs"]),
                })

    base = {"network": nid, "group": group, "n": n, "mechanism": mech, "q": q_val}
    retro_rows = []
    for qname, lst in retro_acc.items():
        df = pd.DataFrame(lst)
        row = {**base, "quantifier": qname, **df.mean().to_dict()}
        row["bound_violations"] = int(df["bound_violations"].sum())
        row["false_certified"] = int(df["false_certified"].sum())
        retro_rows.append(row)
    pros_rows = []
    for (vname, qname), lst in pros_acc.items():
        df = pd.DataFrame(lst)
        row = {**base, "variant": vname, "quantifier": qname, **df.mean().to_dict()}
        row["min_score_coverage"] = float(df["score_coverage"].min())
        row["false_certified"] = int(df["false_certified"].sum())
        pros_rows.append(row)
    hop_rows = []
    for vname, lst in hop_acc.items():
        df = pd.DataFrame(lst)
        hop_rows.append({**base, "variant": vname, **df.mean().to_dict(), "min_node_allhop_coverage": float(df["node_allhop_coverage"].min())})
    return retro_rows, pros_rows, hop_rows


def main() -> None:
    t0 = time.time()
    tasks = [(n_i, nid, grp, m_i, mech, q) for n_i, (nid, grp) in enumerate(NETS) for m_i, (mech, q) in enumerate(MECHS)]
    workers = int(os.environ.get("QGC_WORKERS", "2"))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(run_setting, tasks))
    retro = pd.DataFrame([r for res in results for r in res[0]])
    pros = pd.DataFrame([r for res in results for r in res[1]])
    hop = pd.DataFrame([r for res in results for r in res[2]])
    retro.to_csv(OUT_DIR / "exp6b_retrospective_by_network.csv", index=False)
    pros.to_csv(OUT_DIR / "exp6b_prospective_envelopes.csv", index=False)
    hop.to_csv(OUT_DIR / "exp6b_hop_coverage.csv", index=False)

    pd.set_option("display.width", 250)
    print("Retrospective bound violations:", int(retro["bound_violations"].sum()),
          "| retrospective false certificates:", int(retro["false_certified"].sum()))
    print(retro.groupby(["mechanism", "q", "quantifier"])[
        ["tightness_ratio_of_means", "frac_bound_equals_change", "frac_mixed_sign_nodes", "frac_zero_change", "certified_pair_frac", "preserved_pair_frac"]
    ].mean().to_string(float_format=lambda x: f"{x:.3f}"))
    print(hop.groupby(["variant", "mechanism", "q"])[["hop_coverage", "node_allhop_coverage"]].mean().to_string(float_format=lambda x: f"{x:.3f}"))
    print(pros.groupby(["variant", "quantifier"])[
        ["score_coverage", "tightness_ratio_of_means", "certified_pair_frac", "false_cert_rate", "preserved_pair_frac"]
    ].mean().to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"exp6b completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
