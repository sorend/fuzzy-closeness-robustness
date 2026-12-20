# Quantifier-guided closeness under network measurement error (`robust_qgc`)

Python library, experiment scripts, seeds and network-level results for the manuscript
*What does a stable closeness ranking recover? Quantifier-guided closeness in noisy networks*
(S. A. Davidsen and E. Sreedevi).

Quantifier-guided closeness (QGC) ranks vertices by an ordered weighted average of their
reciprocal shortest-path distances. A power quantifier `Q_p(r) = r^p` sets how much weight nearby
vertices receive: `p = 1` gives harmonic closeness, `p < 1` favours local reach. The experiments
compare the rankings produced on deliberately corrupted versions of 24 empirical networks with
several clean references.

[`results/MANIFEST.md`](results/MANIFEST.md) maps every figure, table and quoted number of the
manuscript to its script, seeds and result files.

## Quick start

```bash
uv sync                                   # Python >= 3.14; pinned versions in uv.lock
uv run pytest -q                          # unit tests
bash experiments/run_all.sh               # download data, rerun every experiment, run the tests
bash experiments/run_all.sh exp1b exp5    # or selected stages only
```

## Example

```python
import igraph as ig
from robust_qgc import PowerQuantifier, compute_reach_curves, qgc_from_reach, select_by_perturbation_bootstrap

g = ig.Graph.Famous("Zachary")
reach = compute_reach_curves(g)                       # one all-pairs BFS serves every exponent
harmonic = qgc_from_reach(reach, PowerQuantifier(1.0))
local = qgc_from_reach(reach, PowerQuantifier(0.25))

# Observed-graph perturbation bootstrap selector: no clean reference graph is used,
# but the analyst must assume an error mechanism and rate (q_est).
sel = select_by_perturbation_bootstrap(g, mechanism="spurious_edges", q_est=0.15)
print("Selected quantifier:", sel.selected_quantifier.name)
```

## Repository layout

- `src/robust_qgc/` — the library (version 0.1.0):
  - `quantifiers.py`: RIM quantifiers (`PowerQuantifier`, `ExponentialQuantifier`, `PiecewiseLinearQuantifier`, `StepQuantifier`), andness/orness, derivatives and moduli of continuity.
  - `centrality.py`: exact QGC from `igraph` all-pairs BFS reach curves (`compute_reach_curves`, `qgc_from_reach`, `qgc_multi_from_reach`), a direct OWA reference implementation, and baselines (harmonic, Wasserman–Faust closeness, distance decay, degree, PageRank, eigenvector, k-core, betweenness).
  - `bounds.py`: global and localized perturbation bounds, pairwise order certificates, hop-level reach statistics.
  - `perturbations.py`: error models (random missing and spurious edges, degree-biased tie loss, survey non-response with union tie reconstruction, random node loss, boundary omission, combined noise).
  - `metrics.py`: top-k Jaccard, extrapolated RBO, Kendall's tau-b, Spearman, precision@k, AP, AUROC; index or random tie-breaking.
  - `selector.py`: observed-graph perturbation bootstrap selector and a static mechanism-rule lookup.
  - `imputation.py`: simple impute- and prune-then-rank baselines.
  - `uncertain.py`, `breakdown.py`: uncertain-graph (possible-world, CVaR) closeness and adversarial top-k attacks.
- `data/download_datasets.py` — downloads and preprocesses the public datasets into `data/cache/`; `data/preprocessing_audit.py` reports what preprocessing removed.
- `experiments/` — one script per experiment, and `run_all.sh`.
- `results/` — network-level results written by the scripts, and `MANIFEST.md`.
- `tests/` — unit tests.

## Data

```bash
uv run python data/download_datasets.py     # downloads to data/raw/, writes data/cache/
uv run python data/preprocessing_audit.py   # -> results/preprocessing/benchmark_preprocessing.csv
```

The 24 benchmark networks come from Netzschleuder and SNAP. Preprocessing: self-loops removed;
directed sources symmetrized (a tie exists if an arc exists in either direction); parallel edges
and layers collapsed; weights, signs and timestamps discarded; restriction to the largest connected
component. The script also downloads datasets used by experiments that are not part of this
repository.

## Reproducing the results

All experiments are deterministic given the seeds fixed in each script (listed in
`results/MANIFEST.md`). `bash experiments/run_all.sh` runs them in dependency order; it pins
BLAS/OpenMP threads to 1 and uses `QGC_WORKERS=2` worker processes by default. A full run takes
roughly four hours on a laptop. Individual steps can be run directly, e.g.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 QGC_WORKERS=2 uv run python experiments/exp1b_fixed_target.py
```

## Citing

If you use this repository, please cite the manuscript:

Davidsen, S. A., & Sreedevi, E. (2026). *What does a stable closeness ranking recover? Quantifier-guided closeness in noisy networks*. Manuscript as submitted.

```bibtex
@misc{davidsen2026stable,
  author       = {Davidsen, S. A. and Sreedevi, E.},
  title        = {What does a stable closeness ranking recover? Quantifier-guided closeness in noisy networks},
  year         = {2026},
  note         = {Manuscript as submitted}
}
```
