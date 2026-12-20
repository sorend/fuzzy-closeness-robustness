"""Experiment 5 (revision): selector evaluation with uncertainty, misspecification, fixed-target
recovery, and a matched Martin--Niemeyer (2019) estimator-tracking analysis.

Raw, trial-level artifacts only (analysis is in ``exp5_selector_analysis.py``):

* ``results/exp5/exp5r_candidates.csv`` -- one row per (network, scenario, trial, candidate p):
  - true clean-to-observed agreement of the candidate's own ranking (self_rbo/self_j5/self_kendall),
  - fixed-target agreement with the clean harmonic ranking C_harm(G) (tgt_rbo/tgt_j5/tgt_kendall),
  - observed-graph (Martin-style) bootstrap estimates under the correctly specified mechanism and
    rate for B in {3, 6, 10, 20} draws (est_<ref>_<metric>_B<b>), ref = self | harmonic.
* ``results/exp5/exp5r_misspec.csv`` -- one row per (network, scenario, trial, assumed config,
  candidate): B = 6 self-RBO bootstrap estimate under wrong rates (q/2, 2q), wrong mechanisms,
  and (for mixed truths) single components. Restricted to networks with n <= 2000 (budget).

Reproducibility: test observations use the original exp5 seeds (50000 + 100*idx + s); the first
6 bootstrap draws per observation use the original exp5 stream (80000 + 100*idx + s), so the
B = 6 / six-candidate selector reproduces ``exp5_selector_eval.csv``; draws 7..20 use the
independent stream 90000 + 100*idx + s. Misspecified runs use 120000 + 1000*idx + 20*s + c.

Run:  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 QGC_WORKERS=2 uv run python experiments/exp5_selector_revision.py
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
    PowerQuantifier,
    apply_mechanism_spec,
    compute_reach_curves,
    estimate_perturbation_stability,
    kendall_tau,
    qgc_multi_from_reach,
    rbo,
    topk_jaccard,
)

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "data" / "cache" / "benchmarks"
OUT_DIR = ROOT / "results" / "exp5"
RAW_DIR = OUT_DIR / "raw_revision"

FINE_P = (0.1, 0.15, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
CANDS = [PowerQuantifier(p) for p in FINE_P]
HARM = PowerQuantifier(1.0)
N_TRIALS = 5
B_FIRST = 6  # original exp5 bootstrap stream
B_MAX = 20
B_LEVELS = (3, 6, 10, 20)
MISSPEC_MAX_N = 2000
EST_KEYS = ("self_rbo", "self_kendall", "self_jaccard", "harmonic_rbo", "harmonic_kendall")

# Assumed-mechanism family used for wrong-mechanism tests and the mechanism-pooled selector.
ASSUMED_FAMILY = (
    "missing_edges",
    "spurious_edges",
    "degree_biased_hub_fatigue",
    "nonresponse_reconstructed",
    "nodes_missing",
)

# (scenario id, true mechanism spec, nominal rate q). Indices 0..7 are the original exp5 order.
SCENARIOS: list[tuple[str, object, float]] = [
    ("missing_edges", "missing_edges", 0.20),
    ("spurious_edges", "spurious_edges", 0.20),
    ("degree_biased_hub_fatigue", "degree_biased_hub_fatigue", 0.20),
    ("nonresponse_reconstructed", "nonresponse_reconstructed", 0.20),
    ("nonresponse_reconstructed", "nonresponse_reconstructed", 0.30),
    ("nodes_missing", "nodes_missing", 0.20),
    ("boundary_community", "boundary_community", 0.20),
    ("combined_noise", "combined_noise", 0.10),
    ("mixed_missing_hub", (("missing_edges", 0.10), ("degree_biased_hub_fatigue", 0.10)), 0.20),
    ("mixed_nonresp_spurious", (("nonresponse_reconstructed", 0.20), ("spurious_edges", 0.10)), 0.20),
]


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


def _scale_spec(spec, q: float, factor: float):
    if isinstance(spec, str):
        return spec, q * factor
    return tuple((m, r * factor) for m, r in spec), q


def misspec_configs(spec, q: float) -> list[tuple[str, object, float]]:
    """(label, assumed spec, assumed rate) for wrong-rate / wrong-mechanism / component runs."""
    cfgs: list[tuple[str, object, float]] = []
    s_half, q_half = _scale_spec(spec, q, 0.5)
    s_dbl, q_dbl = _scale_spec(spec, q, 2.0)
    cfgs.append(("rate_half", s_half, q_half))
    cfgs.append(("rate_double", s_dbl, q_dbl))
    seen: set[tuple[str, float]] = set()
    if not isinstance(spec, str):
        for name, rate in spec:
            cfgs.append((f"component:{name}", name, float(rate)))
            seen.add((name, round(float(rate), 6)))
    q_nom = q if (isinstance(spec, str) and spec != "combined_noise") else 0.20
    for m in ASSUMED_FAMILY:
        if isinstance(spec, str) and m == spec:
            continue
        if (m, round(q_nom, 6)) in seen:
            continue
        cfgs.append((f"wrongmech:{m}", m, q_nom))
    return cfgs


def _spec_label(spec) -> str:
    if isinstance(spec, str):
        return spec
    return "+".join(f"{m}@{r:g}" for m, r in spec)


def _eval_network(net_id: str, domain: str, idx: int, do_misspec: bool) -> dict:
    t0 = time.time()
    g_clean = _load_graph(BENCH_DIR / f"{net_id}.edgelist")
    r_clean = compute_reach_curves(g_clean)
    s_clean = qgc_multi_from_reach(r_clean, CANDS, decay="harmonic")
    harm_clean = s_clean[HARM.name]

    cand_rows: list[dict] = []
    mis_rows: list[dict] = []
    for s_i, (scen, spec, q_val) in enumerate(SCENARIOS):
        rng_test = np.random.default_rng(50000 + idx * 100 + s_i)
        rng_boot = np.random.default_rng(80000 + idx * 100 + s_i)
        rng_extra = np.random.default_rng(90000 + idx * 100 + s_i)
        cfgs = misspec_configs(spec, q_val) if do_misspec else []
        rng_cfg = [np.random.default_rng(120000 + idx * 1000 + s_i * 20 + c) for c in range(len(cfgs))]

        for t in range(N_TRIALS):
            g_obs, surv = apply_mechanism_spec(g_clean, spec, q_val, rng_test)
            r_obs = compute_reach_curves(g_obs)
            s_obs = qgc_multi_from_reach(r_obs, CANDS, decay="harmonic")
            harm_ref = harm_clean if surv is None else harm_clean[surv]

            kw = dict(
                q_est=q_val, candidates=CANDS, metrics=("rbo", "kendall", "jaccard"),
                references=("self", "harmonic"), decay="harmonic",
            )
            est = estimate_perturbation_stability(g_obs, spec, n_boot=B_FIRST, rng=rng_boot, **kw)
            est = est.concat(
                estimate_perturbation_stability(g_obs, spec, n_boot=B_MAX - B_FIRST, rng=rng_extra, **kw)
            )

            for j, c in enumerate(CANDS):
                ref = s_clean[c.name] if surv is None else s_clean[c.name][surv]
                row = {
                    "network": net_id, "domain": domain, "n": g_clean.vcount(),
                    "scenario": scen, "spec": _spec_label(spec), "q": q_val, "trial": t,
                    "p": c.p,
                    "self_rbo": rbo(ref, s_obs[c.name], p=0.95),
                    "self_j5": topk_jaccard(ref, s_obs[c.name], k_frac=0.05),
                    "self_kendall": kendall_tau(ref, s_obs[c.name]),
                    "tgt_rbo": rbo(harm_ref, s_obs[c.name], p=0.95),
                    "tgt_j5": topk_jaccard(harm_ref, s_obs[c.name], k_frac=0.05),
                    "tgt_kendall": kendall_tau(harm_ref, s_obs[c.name]),
                }
                for key in EST_KEYS:
                    col = est.values[key][:, j]
                    for b in B_LEVELS:
                        row[f"est_{key}_B{b}"] = float(col[:b].mean())
                row["est_self_rbo_sd_B20"] = float(est.values["self_rbo"][:, j].std(ddof=1))
                cand_rows.append(row)

            for c_i, (label, a_spec, a_q) in enumerate(cfgs):
                e = estimate_perturbation_stability(
                    g_obs, a_spec, q_est=a_q, candidates=CANDS, n_boot=B_FIRST,
                    metrics=("rbo",), references=("self",), rng=rng_cfg[c_i],
                )
                m = e.values["self_rbo"].mean(axis=0)
                for j, c in enumerate(CANDS):
                    mis_rows.append({
                        "network": net_id, "scenario": scen, "q": q_val, "trial": t,
                        "config": label, "assumed_spec": _spec_label(a_spec), "assumed_q": a_q,
                        "p": c.p, "est_self_rbo_B6": float(m[j]),
                    })

    pd.DataFrame(cand_rows).to_csv(RAW_DIR / f"{net_id}_candidates.csv", index=False)
    if mis_rows:
        pd.DataFrame(mis_rows).to_csv(RAW_DIR / f"{net_id}_misspec.csv", index=False)
    return {"network": net_id, "seconds": time.time() - t0, "misspec": do_misspec}


def main() -> None:
    t0 = time.time()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with open(BENCH_DIR / "metadata.json") as f:
        meta = json.load(f)
    only = os.environ.get("EXP5_ONLY")
    jobs = [(m["id"], m["domain"], idx, int(m["n"]) <= MISSPEC_MAX_N) for idx, m in enumerate(meta)]
    if only:
        keep = set(only.split(","))
        jobs = [j for j in jobs if j[0] in keep]
    jobs = [j for j in jobs if not (RAW_DIR / f"{j[0]}_candidates.csv").exists()]
    n_of = {m["id"]: int(m["n"]) for m in meta}
    jobs.sort(key=lambda j: -n_of[j[0]])

    workers = int(os.environ.get("QGC_WORKERS", "2"))
    timings = []
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as ex:
        futs = {ex.submit(_eval_network, *j): j[0] for j in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            timings.append(res)
            print(f"  done {res['network']:22s} {res['seconds']:8.1f}s (wall {time.time() - t0:.0f}s)", flush=True)

    if only:
        return
    cand = pd.concat([pd.read_csv(RAW_DIR / f"{m['id']}_candidates.csv") for m in meta], ignore_index=True)
    cand.to_csv(OUT_DIR / "exp5r_candidates.csv", index=False)
    mis_files = [RAW_DIR / f"{m['id']}_misspec.csv" for m in meta if (RAW_DIR / f"{m['id']}_misspec.csv").exists()]
    pd.concat([pd.read_csv(p) for p in mis_files], ignore_index=True).to_csv(OUT_DIR / "exp5r_misspec.csv", index=False)
    tpath = OUT_DIR / "exp5r_timings.csv"
    old = pd.read_csv(tpath) if tpath.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame(timings)], ignore_index=True).to_csv(tpath, index=False)
    print(f"Experiment 5 (revision) completed in {time.time() - t0:.1f}s; workers={workers}")


if __name__ == "__main__":
    main()
