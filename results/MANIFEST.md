# Artifact manifest: manuscript displays and numbers → scripts, seeds, result files

This manifest maps every figure, table and quoted number of the manuscript *What does a stable
closeness ranking recover? Quantifier-guided closeness in noisy networks* to the script that
produces it, the seeds it uses and the result files in this repository.

All commands are run from the repository root as
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 QGC_WORKERS=2 uv run python <script>`.
`bash experiments/run_all.sh [stage ...]` runs every step in dependency order (stages
`data exp1 exp1b exp5 exp6 tests`). Data must first be fetched with
`uv run python data/download_datasets.py`. Package version: `robust-qgc 0.1.0`. Library versions
are pinned in `uv.lock` (reference environment: Python 3.14.10, python-igraph 1.0.0, NumPy 2.5.5,
SciPy 1.18.1, pandas 3.1.2).

Seed convention: all randomness uses `numpy.random.default_rng(seed)` with integer seeds fixed in
the scripts; *i* = network index in `data/cache/benchmarks/metadata.json` order (0–23), *s* =
scenario index in the script's scenario list, *n*/*m* = network/mechanism index in exp6,
*c* = misspecification configuration index in exp5. Perturbation seeds are assigned per
(network, scenario) task, so results do not depend on `QGC_WORKERS`.

## Data and preprocessing

| Item | Script | Seeds | Artifacts |
|---|---|---|---|
| 24 benchmark networks (Netzschleuder, SNAP) | `data/download_datasets.py` | none (deterministic) | `data/raw/*`, `data/cache/benchmarks/*.edgelist`, `data/cache/benchmarks/metadata.json` (gitignored; recreated by the script) |
| Preprocessing audit (symmetrization, parallel edges, self-loops, largest component) | `data/preprocessing_audit.py` | none | `results/preprocessing/benchmark_preprocessing.csv` |

The download script also fetches datasets used by experiments that are not part of this
repository; those downloads are not needed for the results below.

## Displays

| Display | Result files | Produced by |
|---|---|---|
| Fig. 1 (one observed ranking, two clean references) | `results/exp1b/fixed_target_tests.csv` (fixed `p=0.25`, estimands `self` and `target`, network-bootstrap intervals; recovery markers use `p_holm_full`, 352-test family); `results/exp1/exp1c_effects_all.csv` (`fixed r^0.25` rows, 44-test self-stability family) | `exp1b_fixed_target.py` → `exp1b_fixed_target_analysis.py`; `exp1_error_injection.py` → `exp1c_inference.py` |
| Fig. 2 (nine-vertex rank reversal) | none; the scores follow from the reach-curve formula and can be checked with `robust_qgc.qgc_from_reach` | — |
| Fig. 3 (agreement across the exponent grid) | `results/exp1b/fixed_target_summary.csv` (ten-point grid, `q=0.2`) | `exp1b_fixed_target.py` → `exp1b_fixed_target_analysis.py` |
| Table 1 (held-out exponent against both references) | Self-stability: `results/exp1/exp1c_effects_all.csv` (`LONO-selected` rows). Recovery: `results/exp1/exp1c_lono_target.csv` (22-test Holm family); held-out choices in `exp1c_lono_choices.csv`; harmonic levels in `results/exp1b/fixed_target_summary.csv` | `exp1c_inference.py`; `exp1c_lono_target.py` (needs `exp1c_lono_choices.csv` and `results/exp1b/fixed_target_per_network.csv`) |
| Table 2 (each clean ranking recovered by its own exponent) | `results/exp1/exp1h_cross_matrix.csv` (`ALL_SCENARIOS_MEAN` rows); tests with clean `p=0.25` as target in `exp1h_cross_tests.csv` (22-test Holm family); `exp1h_cross_per_network.csv`, `exp1h_cross_raw.csv.gz` | `exp1h_cross_target.py` (≈3 min with `QGC_WORKERS=6`) |
| Table 3 (clean-graph diagnostics) | `results/exp1b/small_p_diagnostics_summary.csv` (`kendall_degree_mean`, `hop1_cov_share_mean`, `j5_vs_harmonic_clean_mean`) | `exp1b_small_p_diagnostics.py` |
| Table 4 (choosing `p` from the observation) | `results/exp5/exp5r_table_main.csv`, `exp5r_target.csv`, `exp5r_paired.csv` (eight primary settings) | `exp5_selector_revision.py` → `exp5_selector_analysis.py` |

## Numbers quoted in the text

| Claim | Result files | Produced by |
|---|---|---|
| Reach-bound certificates at 5% uniform edits (71.3% / 65.0% / 41.9% of strict pairs) and the edit-count envelope that certifies no pairs (Sect. 2.2) | `results/exp6/exp6b_retrospective_by_network.csv` (`certified_pair_frac`), `exp6b_prospective_envelopes.csv`, `exp6_bounds_tightness.csv` | `exp6_bounds_tightness.py`, `exp6b_prospective_envelopes.py` |
| Mean self-stability and recovery at `p=0.25` and `p=0.5`, wins per network, RBO contrast (Sect. 4.1) | `results/exp1b/fixed_target_tests.csv` (`ALL_SCENARIOS_MEAN` rows), `fixed_target_per_network.csv`, `fixed_target_summary.csv` | `exp1b_fixed_target_analysis.py` |
| Scenario-level self-stability and recovery (boundary omission, non-response) | `results/exp1b/fixed_target_summary.csv` | as above |
| Hub fatigue: `p=0.75`, `p=0.5`, `p=0.25` recovery tests; harmonic best in 12 of 22 scenario–metric combinations (Sect. 4.2) | `results/exp1b/fixed_target_tests.csv`, `fixed_target_summary.csv` | as above |
| Impute-then-rank pipelines (−4.8 points at 20% deletion; +7.5 points at 30% non-response with known non-respondents; 78-test family) | `results/exp1/exp1g_tests.csv`, `exp1g_per_network.csv`, `exp1g_diag_summary.csv` | `exp1g_imputation_pipelines.py` (`--analysis-only` re-analyses) |
| Degree-tied pairs resolved by `p=0.1` (Sect. 5) | `results/exp1b/small_p_diagnostics_summary.csv` (`degree_ties_resolved_mean`) | `exp1b_small_p_diagnostics.py` |
| Degree and PageRank: self-stability gains and recovery losses | `results/exp1b/fixed_target_tests.csv`, `fixed_target_per_network.csv` | `exp1b_fixed_target_analysis.py` |
| Independent tie-breaking (degree, step quantifier, smooth power quantifiers); the quantifier "most" against `p=0.1` | `results/exp1/exp1e_tie_summary.csv`, `exp1e_pwl_summary.csv`, `exp1e_pwl_grid_long.csv` | `exp1e_ties_pwl.py` |
| Convex `p=2` more self-stable than `p=0.1` on four networks under 20% non-response (a fifth difference, `facebook_org_s1`, is 2e-16 floating-point noise) | `results/exp1b/fixed_target_per_network.csv` (estimand `self`) | `exp1b_fixed_target_analysis.py` |
| Selector against the static comparator; harmonic-referenced selection rule; misspecified mechanism and rate (Sect. 6) | `results/exp5/exp5r_paired.csv`, `exp5r_static_heldout.csv`, `exp5r_target.csv`, `exp5r_misspec_summary.csv` (`self_rbo`, `tgt_rbo`, `harmonic_rbo`) | `exp5_selector_analysis.py` |

## Scripts, seeds and outputs

| Script | Seeds | Outputs |
|---|---|---|
| `exp1_error_injection.py` (~1 h) | perturbations `10000+100i+s` (10 sequential replicates per task) | `results/exp1/exp1_raw.csv.gz`, `exp1_per_network.csv`, `exp1_real_summary.csv`, `exp1_stat_tests.csv` |
| `exp1c_inference.py` (~5 s) | network bootstrap, sign-flip and leave-one-network-out `20261202` | `results/exp1/exp1c_effects_all.csv`, `exp1c_lono_choices.csv`, `exp1c_selection_levels.json`, `exp1c_yager_gaps.csv` |
| `exp1e_ties_pwl.py` (~16 min) | perturbations `10000+100i+s`; random ties `777000+100i+s` | `results/exp1/exp1e_raw.csv.gz`, `exp1e_tie_summary.csv`, `exp1e_pwl_summary.csv`, `exp1e_pwl_grid_long.csv`, `exp1e_repro_check.csv` |
| `exp1g_imputation_pipelines.py` (~20 min) | perturbations `10000+100i+s`; imputation `40000+100i+s`; bootstrap `20261203` | `results/exp1/exp1g_raw.csv.gz`, `exp1g_diagnostics.csv.gz`, `exp1g_per_network.csv`, `exp1g_tests.csv`, `exp1g_diag_summary.csv`, `exp1g_seed_check.csv` |
| `exp1b_fixed_target.py` (~13 min) | perturbations `10000+100i+s` (identical graphs to exp1); random ties `30000+100i+s` | `results/exp1b/fixed_target_raw.csv.gz` |
| `exp1b_fixed_target_analysis.py` (~2 min) | network bootstrap `20261202` (B = 10,000) | `results/exp1b/fixed_target_per_network.csv`, `fixed_target_summary.csv`, `fixed_target_tests.csv`, `harmonic_fixed_target_reference*.csv` |
| `exp1b_small_p_diagnostics.py` (~1 min) | none (clean graphs) | `results/exp1b/small_p_diagnostics_summary.csv`, `small_p_diagnostics_per_network.csv` |
| `exp1c_lono_target.py` (~5 s) | bootstrap `20261202` (B = 10,000) | `results/exp1/exp1c_lono_target.csv` |
| `exp1h_cross_target.py` (~3 min) | perturbations `10000+100i+s`; bootstrap `20261202` | `results/exp1/exp1h_cross_raw.csv.gz`, `exp1h_cross_per_network.csv`, `exp1h_cross_matrix.csv`, `exp1h_cross_tests.csv`, `exp1h_seed_check.csv` |
| `exp5_selector_revision.py` (~1.7 h; resumable) | test observations `50000+100i+s`; bootstrap draws 1–6 `80000+100i+s`, draws 7–20 `90000+100i+s`; misspecified runs `120000+1000i+20s+c` | `results/exp5/exp5r_candidates.csv`, `exp5r_misspec.csv`, `exp5r_timings.csv`, `raw_revision/` |
| `exp5_selector_analysis.py` (~1–2 min) | CIs `20261202` (10,000 resamples) | `results/exp5/exp5r_table_main.csv`, `exp5r_paired.csv`, `exp5r_target.csv`, `exp5r_tracking.csv`, `exp5r_B_grid.csv`, `exp5r_misspec_summary.csv`, `exp5r_static_heldout.csv`, `exp5r_diameter.csv`, `exp5r_fig6.csv` |
| `exp6_bounds_tightness.py` (~5 min) | observed graphs `6000+50n+m` | `results/exp6/exp6_bounds_tightness.csv`, `exp6_reach_snr.csv` |
| `exp6b_prospective_envelopes.py` (~5.5 min) | observed graphs `6000+50n+m`; re-perturbations `76000+1000n+10m+j` | `results/exp6/exp6b_prospective_envelopes.csv`, `exp6b_hop_coverage.csv`, `exp6b_retrospective_by_network.csv` |

Runtimes are wall-clock times with `QGC_WORKERS=2` on a 12-thread laptop (Intel i7-1255U).
`exp1c_inference.py`, `exp1g_imputation_pipelines.py` and `exp1b_fixed_target_analysis.py` also
write LaTeX table rows (`*.tex`); these are not distributed.

## Notes on determinism

* `exp1b`, `exp1g` and `exp1h` replay the perturbations of `exp1`; `exp1g_seed_check.csv` and
  `exp1h_seed_check.csv` confirm that the overlapping cells agree exactly with `exp1b`.
* `exp1e_repro_check.csv` shows that `exp1e` reproduces `exp1_raw.csv.gz` exactly for every shared
  method (maximum |ΔJ5| and |ΔRBO| = 0).
* The four synthetic networks of `exp1_error_injection.py` are now generated after
  `random.seed(2026)`, but the released rows in `results/exp1/exp1_raw.csv.gz` come from an earlier,
  unseeded run; they are not used in any display or number.
* In `exp1_raw.csv.gz` the `base_eigenvector` rows duplicate `base_pagerank`; eigenvector
  centrality is not used in the manuscript. igraph's ARPACK eigenvector centrality is not
  bit-reproducible across runs; every other method reproduces exactly.
* `exp1_raw.csv.gz` and `exp1_per_network.csv` were produced by the original run of
  `exp1_error_injection.py`; the later scripts reproduce them exactly where they overlap.
