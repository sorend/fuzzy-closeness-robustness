"""Fixed-target recovery of the held-out (leave-one-network-out) exponent of Experiment 1c.

exp1c_inference.py chooses, for every held-out network, the exponent that maximized mean
self-stability on the other 23 networks (results/exp1/exp1c_lono_choices.csv).  This script
evaluates the SAME per-network choices against the fixed clean target (clean harmonic
closeness), using the replicate means of exp1b (identical perturbations):

    d_i = A(C_{p_i}(G'_i), H(G_i)) - A(H(G'_i), H(G_i)),   p_i = exponent chosen without network i.

Family: 11 scenarios x 2 metrics (J5 rule evaluated with J5, RBO rule with RBO) = 22 tests,
Holm-adjusted.  Percentile bootstrap over networks (B = 10,000, seed 20261202), two-sided
Wilcoxon signed-rank test.  As a check, the self-stability differences recomputed from the
exp1b replicate means are compared with exp1c's diff_vs_harm.

Output: results/exp1/exp1c_lono_target.csv
Run:    uv run python experiments/exp1c_lono_target.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
LONO = ROOT / "results" / "exp1" / "exp1c_lono_choices.csv"
PER_NET = ROOT / "results" / "exp1b" / "fixed_target_per_network.csv"
OUT = ROOT / "results" / "exp1" / "exp1c_lono_target.csv"

HARM = "linear (p=1)"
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
METRICS = ["jaccard_5", "rbo_95"]
B_BOOT = 10_000
BOOT_SEED = 20261202
TOL = 1e-9


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty(p.size)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (p.size - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def main() -> None:
    lono = pd.read_csv(LONO)
    pn = pd.read_csv(PER_NET)
    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    for mech, q in SCENARIOS:
        s = pn[(pn.mechanism == mech) & np.isclose(pn.q, q)]
        for metric in METRICS:
            ch = lono[(lono.mechanism == mech) & np.isclose(lono.q, q) & (lono.metric == metric)].set_index("held_out")
            out = {}
            for estimand in ("target", "self"):
                piv = s[s.estimand == estimand].pivot(index="network", columns="estimator", values=metric)
                nets = ch.index.to_list()
                est = np.array([piv.loc[n, f"r^{ch.loc[n, 'chosen_p']:g}"] for n in nets])
                harm = piv.loc[nets, HARM].to_numpy()
                out[estimand] = (est - harm, est)
            d, est = out["target"]
            self_check = float(np.max(np.abs(out["self"][0] - ch["diff_vs_harm"].to_numpy())))
            idx = rng.integers(0, d.size, size=(B_BOOT, d.size))
            lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
            rows.append(
                {
                    "mechanism": mech,
                    "q": q,
                    "metric": metric,
                    "mean_lono_target": float(est.mean()),
                    "mean_diff": float(d.mean()),
                    "ci_lo": float(lo),
                    "ci_hi": float(hi),
                    "wilcoxon_p": 1.0 if np.all(np.abs(d) < TOL) else float(wilcoxon(d).pvalue),
                    "wins": int((d > TOL).sum()),
                    "ties": int((np.abs(d) <= TOL).sum()),
                    "losses": int((d < -TOL).sum()),
                    "n_networks": int(d.size),
                    "max_abs_self_check": self_check,
                }
            )
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df["wilcoxon_p"].to_numpy())
    df.to_csv(OUT, index=False)
    pd.set_option("display.width", 250)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
