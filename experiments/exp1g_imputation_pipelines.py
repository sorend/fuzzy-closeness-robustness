"""Experiment 1g (L05): impute/prune-then-rank pipelines on the fixed-target estimand.

Question: given only the observed graph G' plus disclosed knowledge of the error mechanism and
its rate q, do simple reconstruction pipelines (impute missing ties / prune spurious ties, then
rank) recover the fixed clean target C_harm(G) better than ranking G' directly?

Target and scoring are those of experiments/exp1b_fixed_target.py: target = harmonic closeness
of the clean graph, C_harm(G); estimators are scored by top-5% Jaccard (J5) and RBO_0.95 (plus
Kendall tau_b and Spearman rho, descriptive). Perturbations reuse the exp1 seed scheme
(default_rng(10000 + 100 * network_index + scenario_index), 10 sequential replicates), so G' is
identical to the self-stability and fixed-target benchmarks; this is verified against
results/exp1b/fixed_target_raw.csv.gz. Imputation randomness uses an independent stream
(default_rng(40000 + 100 * network_index + scenario_index)).

Information given to the analyst (matched across pipelines): the mechanism and the rate q.
Nothing else, except for the non-respondent variant, which additionally assumes that the
analyst knows WHICH nodes did not respond (as in a survey with a known respondent list).

Pipelines (budgets are the expected number of affected edges implied by q and |E'|):
  * missing edges (uniform q = 0.10, 0.20; peripheral and hub-fatigue q = 0.20):
      imp_ra_top     add round(q/(1-q)|E'|) non-edges with the highest resource-allocation score
      imp_ra_mi5     same budget, 5 draws without replacement with prob. proportional to RA;
                     harmonic scores averaged over draws (multiple imputation)
      imp_ramech_top degree-biased scenarios only: RA x (d_u d_v)^{+1} (hub fatigue) or ^{-1}
                     (peripheral), i.e. the score is weighted by the known mechanism
  * spurious edges (q = 0.10, 0.20):
      prune_ecc      remove round(q/(1+q)|E'|) edges with the lowest edge clustering
                     coefficient (Radicchi et al. 2004); edges at degree-1 nodes are kept
      prune_cn       same, ranking edges by number of common neighbours (ties at random)
  * reconstructed non-response (q = 0.20, 0.30), non-respondent identities known:
      nr_ra_top      add the expected number of lost non-respondent/non-respondent ties
                     (pi/(1-pi)|E'|, pi = k(k-1)/(n(n-1))) with the highest RA score among
                     non-respondent pairs
      nr_pa_mi5      same budget, preferential attachment (d_u+1)(d_v+1), 5 draws averaged
      nr_rand_mi5    same budget, uniformly random non-respondent pairs, 5 draws averaged
    Without identities, G' already is the union reconstruction of Smith et al. (2022).
  * combined noise (0.10/0.10): prune_ecc then imp_ra_top (prune_imp).
Rankers on the reconstructed graph: harmonic closeness (all pipelines); QGC r^0.5 and r^0.75
for the deterministic pipelines. Baselines on G': harmonic, r^0.5, r^0.75, decay_0.5.
Node-loss and boundary scenarios are not evaluated (no edge-level reconstruction applies).

Outputs (results/exp1/):
  exp1g_raw.csv.gz           one row per network x scenario x replicate x estimator
  exp1g_diagnostics.csv.gz   imputation/pruning budgets and precision per replicate
  exp1g_per_network.csv      replicate-averaged per network
  exp1g_tests.csv            paired differences vs harmonic(G'), bootstrap CIs, Wilcoxon, Holm
  exp1g_diag_summary.csv     mean budgets and precision per scenario and pipeline
  exp1g_seed_check.csv       agreement of harmonic(G') / r^0.5 / r^0.75 with exp1b rows

Run:
  QGC_WORKERS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python experiments/exp1g_imputation_pipelines.py
  (--analysis-only re-runs only the statistics.)
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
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
from scipy.stats import wilcoxon

from robust_qgc import (
    PowerQuantifier,
    combined_missing_spurious,
    compute_reach_curves,
    decay_increments,
    expected_combined_counts,
    expected_missing_count,
    expected_nonresponse_missing_count,
    expected_spurious_count,
    impute_edges,
    kendall_tau,
    missing_edges_degree_biased,
    missing_edges_random,
    nonresponse_reconstructed,
    prune_edges,
    qgc_multi_from_reach,
    rbo,
    spearman_rho,
    spurious_edges_random,
    topk_jaccard,
)

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "data" / "cache" / "benchmarks"
OUT_DIR = ROOT / "results" / "exp1"
EXP1B_RAW = ROOT / "results" / "exp1b" / "fixed_target_raw.csv.gz"

QUANTS = [PowerQuantifier(1.0), PowerQuantifier(0.5), PowerQuantifier(0.75)]
RANKER_KEYS = {"linear (p=1)": "harm", "r^0.5": "r^0.5", "r^0.75": "r^0.75"}

# Same order as exp1 / exp1b so that scenario indices (and hence seeds) coincide.
ALL_SCENARIOS: list[tuple[str, float]] = [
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
SKIP = {"nodes_missing", "boundary_community"}
N_REPS = 10
N_DRAWS = 5
MISSING_BIAS = {"missing_edges": 0.0, "degree_biased_peripheral": -1.0, "degree_biased_hub_fatigue": 1.0}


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


def _scores(g: ig.Graph, with_decay: bool = False) -> dict[str, np.ndarray]:
    reach = compute_reach_curves(g, directed=False)
    raw = qgc_multi_from_reach(reach, QUANTS, decay="harmonic")
    out = {RANKER_KEYS[k]: v for k, v in raw.items()}
    if with_decay:
        out["decay_0.5"] = reach @ decay_increments(reach.shape[1], decay="exponential", delta=0.5) if reach.shape[1] else np.zeros(g.vcount())
    return out


def _harm(g: ig.Graph) -> np.ndarray:
    return _scores(g)["harm"]


def _edge_codes(pairs: np.ndarray, n: int) -> np.ndarray:
    p = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    lo, hi = np.minimum(p[:, 0], p[:, 1]), np.maximum(p[:, 0], p[:, 1])
    return lo * n + hi


def _perturb(g: ig.Graph, mech: str, q: float, rng: np.random.Generator):
    """Apply the exp1 perturbation; for non-response also return the non-respondent mask
    (reconstructed by replaying the generator state, without consuming extra draws)."""
    if mech == "missing_edges":
        return missing_edges_random(g, q, rng), None
    if mech == "spurious_edges":
        return spurious_edges_random(g, q, rng), None
    if mech == "degree_biased_peripheral":
        return missing_edges_degree_biased(g, q, rng, bias="peripheral", gamma=1.0), None
    if mech == "degree_biased_hub_fatigue":
        return missing_edges_degree_biased(g, q, rng, bias="hub_fatigue", gamma=1.0), None
    if mech == "nonresponse_reconstructed":
        replay = np.random.default_rng()
        replay.bit_generator.state = rng.bit_generator.state
        n = g.vcount()
        k_nr = int(round(q * n))
        mask = np.zeros(n, dtype=bool)
        if k_nr > 1 and g.ecount() > 0:
            mask[replay.choice(n, size=min(k_nr, n), replace=False)] = True
        return nonresponse_reconstructed(g, q, rng), mask
    if mech == "combined_noise":
        return combined_missing_spurious(g, q, q, rng), None
    raise ValueError(mech)


def _metrics(target: np.ndarray, s: np.ndarray) -> dict[str, float]:
    return {
        "jaccard_5": topk_jaccard(target, s, k_frac=0.05),
        "rbo_95": rbo(target, s, p=0.95),
        "kendall_tau": kendall_tau(target, s),
        "spearman_rho": spearman_rho(target, s),
    }


def _pipelines(g_obs: ig.Graph, mech: str, q: float, nr_mask, imp_rng: np.random.Generator):
    """Yield (pipeline_name, {ranker: scores}, diag dict) for one observed graph."""
    m_obs = g_obs.ecount()
    if mech in MISSING_BIAS:
        k = expected_missing_count(m_obs, q)
        g_imp, added = impute_edges(g_obs, k, imp_rng, method="ra", mode="top")
        yield "imp_ra_top", _scores(g_imp), {"k_add": k, "added": added}
        acc, adds = None, []
        for _ in range(N_DRAWS):
            g_d, added_d = impute_edges(g_obs, k, imp_rng, method="ra", mode="sample")
            h = _harm(g_d)
            acc = h if acc is None else acc + h
            adds.append(added_d)
        yield "imp_ra_mi5", {"harm": acc / N_DRAWS}, {"k_add": k, "added": np.concatenate(adds), "draws": N_DRAWS}
        if MISSING_BIAS[mech] != 0.0:
            g_imp, added = impute_edges(g_obs, k, imp_rng, method="ra", mode="top", degree_bias=MISSING_BIAS[mech])
            yield "imp_ramech_top", {"harm": _harm(g_imp)}, {"k_add": k, "added": added}
    elif mech == "spurious_edges":
        k = expected_spurious_count(m_obs, q)
        g_pr, removed = prune_edges(g_obs, k, imp_rng, method="ecc")
        yield "prune_ecc", _scores(g_pr), {"k_rm": k, "removed": removed}
        g_pr, removed = prune_edges(g_obs, k, imp_rng, method="cn")
        yield "prune_cn", {"harm": _harm(g_pr)}, {"k_rm": k, "removed": removed}
    elif mech == "nonresponse_reconstructed":
        k = expected_nonresponse_missing_count(m_obs, g_obs.vcount(), int(nr_mask.sum()))
        g_imp, added = impute_edges(g_obs, k, imp_rng, method="ra", mode="top", node_mask=nr_mask)
        yield "nr_ra_top", _scores(g_imp), {"k_add": k, "added": added}
        for name, meth in (("nr_pa_mi5", "pa"), ("nr_rand_mi5", "random")):
            acc, adds = None, []
            for _ in range(N_DRAWS):
                g_d, added_d = impute_edges(g_obs, k, imp_rng, method=meth, mode="sample", node_mask=nr_mask)
                h = _harm(g_d)
                acc = h if acc is None else acc + h
                adds.append(added_d)
            yield name, {"harm": acc / N_DRAWS}, {"k_add": k, "added": np.concatenate(adds), "draws": N_DRAWS}
    elif mech == "combined_noise":
        k_rm, k_add = expected_combined_counts(m_obs, q, q)
        g_pr, removed = prune_edges(g_obs, k_rm, imp_rng, method="ecc")
        g_imp, added = impute_edges(g_pr, k_add, imp_rng, method="ra", mode="top")
        yield "prune_imp", _scores(g_imp), {"k_rm": k_rm, "removed": removed, "k_add": k_add, "added": added}
    else:
        raise ValueError(mech)


def _run_network(net_id: str, domain: str, edgelist: list[tuple[int, int]], n: int, idx: int) -> tuple[list[dict], list[dict]]:
    g = ig.Graph(n=n, edges=edgelist, directed=False)
    g.simplify(multiple=True, loops=True)
    target = _harm(g)
    clean_codes = _edge_codes(np.asarray(g.get_edgelist()), n)

    rows: list[dict] = []
    diags: list[dict] = []
    for s_idx, (mech, q) in enumerate(ALL_SCENARIOS):
        if mech in SKIP:
            continue
        rng = np.random.default_rng(10000 + idx * 100 + s_idx)
        imp_rng = np.random.default_rng(40000 + idx * 100 + s_idx)
        for rep in range(N_REPS):
            g_obs, nr_mask = _perturb(g, mech, q, rng)
            obs_codes = _edge_codes(np.asarray(g_obs.get_edgelist()), n)
            n_true_missing = int(np.setdiff1d(clean_codes, obs_codes).size)
            n_true_spurious = int(np.setdiff1d(obs_codes, clean_codes).size)
            base = dict(network=net_id, domain=domain, n=n, mechanism=mech, q=q, rep=rep)
            for ranker, s in _scores(g_obs, with_decay=True).items():
                rows.append({**base, "pipeline": "obs", "ranker": ranker, **_metrics(target, s)})
            for pipe, scores, d in _pipelines(g_obs, mech, q, nr_mask, imp_rng):
                for ranker, s in scores.items():
                    rows.append({**base, "pipeline": pipe, "ranker": ranker, **_metrics(target, s)})
                drow = {**base, "pipeline": pipe, "m_clean": g.ecount(), "m_obs": g_obs.ecount(),
                        "n_true_missing": n_true_missing, "n_true_spurious": n_true_spurious}
                if "k_add" in d:
                    add_codes = _edge_codes(d["added"], n)
                    draws = d.get("draws", 1)
                    drow.update(k_add=d["k_add"], n_added=add_codes.size / draws,
                                add_precision=float(np.isin(add_codes, clean_codes).mean()) if add_codes.size else np.nan)
                    drow["add_recall"] = float(np.isin(add_codes, clean_codes).sum() / draws / n_true_missing) if n_true_missing else np.nan
                if "k_rm" in d:
                    rm_codes = _edge_codes(d["removed"], n)
                    spur = ~np.isin(rm_codes, clean_codes)
                    drow.update(k_rm=d["k_rm"], n_removed=rm_codes.size,
                                rm_precision=float(spur.mean()) if rm_codes.size else np.nan,
                                rm_recall=float(spur.sum() / n_true_spurious) if n_true_spurious else np.nan)
                diags.append(drow)
    return rows, diags


def simulate() -> None:
    t0 = time.time()
    workers = int(os.environ.get("QGC_WORKERS", "2"))
    with open(BENCH_DIR / "metadata.json") as f:
        meta = json.load(f)
    tasks = []
    for idx, m in enumerate(meta):
        g = _load_graph(BENCH_DIR / f"{m['id']}.edgelist")
        tasks.append((m["id"], m["domain"], g.get_edgelist(), g.vcount(), idx))
    tasks.sort(key=lambda t: -t[3])
    n_sc = sum(1 for s in ALL_SCENARIOS if s[0] not in SKIP)
    print(f"exp1g: {len(tasks)} networks x {n_sc} scenarios x {N_REPS} reps, {workers} workers", flush=True)
    all_rows: list[dict] = []
    all_diag: list[dict] = []
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        futs = {ex.submit(_run_network, *t): t[0] for t in tasks}
        for fut in as_completed(futs):
            rows, diags = fut.result()
            all_rows.extend(rows)
            all_diag.extend(diags)
            print(f"  done {futs[fut]:22s} ({time.time() - t0:.0f}s)", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(OUT_DIR / "exp1g_raw.csv.gz", index=False, compression="gzip")
    pd.DataFrame(all_diag).to_csv(OUT_DIR / "exp1g_diagnostics.csv.gz", index=False, compression="gzip")
    print(f"Simulation done in {time.time() - t0:.0f}s; {len(all_rows)} rows", flush=True)


# ---------------------------------------------------------------- statistics
METRICS = ["jaccard_5", "rbo_95"]
ALL_METRICS = ["jaccard_5", "rbo_95", "kendall_tau", "spearman_rho"]
B_BOOT = 10_000
BOOT_SEED = 20261203
TOL = 1e-9
REF = "obs|harm"
DESCRIPTIVE = ["obs|r^0.5", "obs|r^0.75", "obs|decay_0.5"]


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


def _boot_ci(d: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, d.size, size=(B_BOOT, d.size))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return float(lo), float(hi)


def _wilcox_p(d: np.ndarray) -> float:
    if np.all(np.abs(d) < TOL):
        return 1.0
    return float(wilcoxon(d).pvalue)


def seed_check(raw: pd.DataFrame) -> pd.DataFrame:
    if not EXP1B_RAW.exists():
        return pd.DataFrame()
    b = pd.read_csv(EXP1B_RAW, usecols=["network", "mechanism", "q", "rep", "estimator", "estimand", "jaccard_5", "rbo_95"])
    b = b[(b["estimand"] == "target") & b["estimator"].isin(["linear (p=1)", "r^0.5", "r^0.75"])].copy()
    b["ranker"] = b["estimator"].map({"linear (p=1)": "harm", "r^0.5": "r^0.5", "r^0.75": "r^0.75"})
    a = raw[raw["pipeline"] == "obs"]
    j = a.merge(b, on=["network", "mechanism", "q", "rep", "ranker"], suffixes=("", "_e1b"))
    j["abs_diff_j5"] = (j["jaccard_5"] - j["jaccard_5_e1b"]).abs()
    j["abs_diff_rbo"] = (j["rbo_95"] - j["rbo_95_e1b"]).abs()
    return j.groupby(["mechanism", "q", "ranker"], as_index=False).agg(
        n_rows=("abs_diff_j5", "size"), max_abs_diff_j5=("abs_diff_j5", "max"), max_abs_diff_rbo=("abs_diff_rbo", "max"))


def analyze() -> None:
    raw = pd.read_csv(OUT_DIR / "exp1g_raw.csv.gz")
    raw["estimator"] = raw["pipeline"] + "|" + raw["ranker"]
    sc = seed_check(raw)
    sc.to_csv(OUT_DIR / "exp1g_seed_check.csv", index=False)
    if len(sc):
        print(f"Seed check vs exp1b: {int(sc['n_rows'].sum())} rows, max |dJ5| = {sc['max_abs_diff_j5'].max():.2e}, "
              f"max |dRBO| = {sc['max_abs_diff_rbo'].max():.2e}")

    per = raw.groupby(["network", "domain", "n", "mechanism", "q", "estimator"], as_index=False)[ALL_METRICS].mean()
    per.to_csv(OUT_DIR / "exp1g_per_network.csv", index=False)

    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    for (mech, q), s in per.groupby(["mechanism", "q"], sort=False):
        ests = sorted(e for e in s["estimator"].unique() if e != REF)
        for metric in METRICS:
            piv = s.pivot(index="network", columns="estimator", values=metric)
            for est in ests:
                d = (piv[est] - piv[REF]).to_numpy()
                lo, hi = _boot_ci(d, rng)
                rows.append(dict(
                    mechanism=mech, q=q, metric=metric, estimator=est,
                    mean_estimator=float(piv[est].mean()), mean_harmonic_obs=float(piv[REF].mean()),
                    mean_diff=float(d.mean()), median_diff=float(np.median(d)), ci_lo=lo, ci_hi=hi,
                    wilcoxon_p=_wilcox_p(d), wins=int((d > TOL).sum()), ties=int((np.abs(d) <= TOL).sum()),
                    losses=int((d < -TOL).sum()), n_networks=int(d.size),
                    in_family=est not in DESCRIPTIVE,
                ))
    tests = pd.DataFrame(rows)
    fam = tests["in_family"].to_numpy()
    tests["p_holm"] = np.nan
    tests.loc[fam, "p_holm"] = holm(tests.loc[fam, "wilcoxon_p"].to_numpy())
    tests.to_csv(OUT_DIR / "exp1g_tests.csv", index=False)
    print(f"Declared family: {int(fam.sum())} tests (pipelines x scenarios x {{J5, RBO}})")

    dg = pd.read_csv(OUT_DIR / "exp1g_diagnostics.csv.gz")
    dsum = dg.groupby(["mechanism", "q", "pipeline"], as_index=False).mean(numeric_only=True).drop(columns=["rep", "n"])
    dsum.to_csv(OUT_DIR / "exp1g_diag_summary.csv", index=False)

    (OUT_DIR / "exp1g_table_rows.tex").write_text(latex_rows(tests, dsum))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    show = tests[["mechanism", "q", "metric", "estimator", "mean_estimator", "mean_harmonic_obs", "mean_diff", "ci_lo", "ci_hi",
                  "wilcoxon_p", "p_holm", "wins", "losses"]].copy()
    for c in ["mean_diff", "ci_lo", "ci_hi"]:
        show[c] = 100 * show[c]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(dsum.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


TABLE_ROWS = [
    (("missing_edges", 0.10), "Missing edges (0.10)", [("imp_ra_top", "RA top-$k$"), ("imp_ra_mi5", "RA draws ($M{=}5$)")]),
    (("missing_edges", 0.20), "Missing edges (0.20)", [("imp_ra_top", "RA top-$k$"), ("imp_ra_mi5", "RA draws ($M{=}5$)")]),
    (("degree_biased_peripheral", 0.20), "Periph.\\ miss.\\ (0.20)",
     [("imp_ra_top", "RA top-$k$"), ("imp_ramech_top", "RA$\\times$mech.\\ top-$k$"), ("imp_ra_mi5", "RA draws ($M{=}5$)")]),
    (("degree_biased_hub_fatigue", 0.20), "Hub fatigue (0.20)",
     [("imp_ra_top", "RA top-$k$"), ("imp_ramech_top", "RA$\\times$mech.\\ top-$k$"), ("imp_ra_mi5", "RA draws ($M{=}5$)")]),
    (("spurious_edges", 0.10), "Spurious edges (0.10)", [("prune_ecc", "Prune ECC"), ("prune_cn", "Prune CN")]),
    (("spurious_edges", 0.20), "Spurious edges (0.20)", [("prune_ecc", "Prune ECC"), ("prune_cn", "Prune CN")]),
    (("nonresponse_reconstructed", 0.20), "Non-resp.\\ (0.20)$^{\\dagger}$",
     [("nr_ra_top", "RA top-$k$"), ("nr_pa_mi5", "PA draws ($M{=}5$)"), ("nr_rand_mi5", "Random ($M{=}5$)")]),
    (("nonresponse_reconstructed", 0.30), "Non-resp.\\ (0.30)$^{\\dagger}$",
     [("nr_ra_top", "RA top-$k$"), ("nr_pa_mi5", "PA draws ($M{=}5$)"), ("nr_rand_mi5", "Random ($M{=}5$)")]),
    (("combined_noise", 0.10), "Combined (0.10/0.10)", [("prune_imp", "Prune ECC + RA")]),
]


def _fmt_pp(v: float) -> str:
    return f"{100 * v:+.1f}".replace("-", "$-$")


def latex_rows(tests: pd.DataFrame, dsum: pd.DataFrame) -> str:
    """Rows for the compact impute-then-rank table (harmonic ranker on the reconstructed graph)."""
    out = []
    for (mech, q), lab, pipes in TABLE_ROWS:
        for i, (pipe, plab) in enumerate(pipes):
            est = f"{pipe}|harm"
            cells = [lab if i == 0 else "", plab]
            d = dsum[(dsum["mechanism"] == mech) & np.isclose(dsum["q"], q) & (dsum["pipeline"] == pipe)].iloc[0]
            if pipe in ("prune_ecc", "prune_cn"):
                cells.append(f"{d['rm_precision']:.2f}")
            elif pipe == "prune_imp":
                cells.append(f"{d['rm_precision']:.2f}/{d['add_precision']:.2f}")
            else:
                cells.append(f"{d['add_precision']:.2f}")
            for metric in METRICS:
                r = tests[(tests["mechanism"] == mech) & np.isclose(tests["q"], q) & (tests["metric"] == metric)
                          & (tests["estimator"] == est)].iloc[0]
                txt = _fmt_pp(r["mean_diff"])
                if r["p_holm"] < 0.05:
                    txt += "$^{\\ast}$"
                    if r["mean_diff"] > 0:
                        txt = "\\textbf{" + txt + "}"
                cells.append(f"{txt} [{_fmt_pp(r['ci_lo'])}, {_fmt_pp(r['ci_hi'])}]")
                cells.append(f"{int(r['wins'])}/{int(r['losses'])}")
            out.append(" & ".join(cells) + " \\\\")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis-only", action="store_true")
    args = ap.parse_args()
    if not args.analysis_only:
        simulate()
    analyze()


if __name__ == "__main__":
    main()
