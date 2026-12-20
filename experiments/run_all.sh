#!/usr/bin/env bash
# Reproduce every result artifact in dependency order.
#
# Usage:  bash experiments/run_all.sh [stage ...]
#   stages (default, in this order): data exp1 exp1b exp5 exp6 tests
#
# Environment:
#   QGC_WORKERS   worker processes for every experiment script (default 2). Seeds are assigned
#                 per (network, scenario) task, so results do not depend on QGC_WORKERS.
#   BLAS/OpenMP threads are pinned to 1 (all parallelism is process-level).
#
# All randomness is seeded inside the scripts; seeds and the result files behind every display
# of the manuscript are listed in results/MANIFEST.md.
#
# Runtimes in the comments are wall-clock times with QGC_WORKERS=2 on a 12-thread laptop
# (Intel i7-1255U). A full run takes roughly 4 hours, dominated by exp1_error_injection.py
# (~1 h) and exp5_selector_revision.py (~1.7 h).
set -euo pipefail
cd "$(dirname "$0")/.."

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export QGC_WORKERS="${QGC_WORKERS:-2}"
PY=(uv run python)

run() {
    local t0=$SECONDS
    echo "==> $*"
    "$@"
    echo "    [$(( SECONDS - t0 )) s] $*"
}

stage_data() {
    run "${PY[@]}" data/download_datasets.py                  # network-dependent; skips files already in data/raw/
    run "${PY[@]}" data/preprocessing_audit.py                # ~1 min; -> results/preprocessing/
}

# Self-stability benchmark and its re-analyses.
stage_exp1() {
    run "${PY[@]}" experiments/exp1_error_injection.py        # ~1 h; -> results/exp1/exp1_raw.csv.gz, exp1_per_network.csv, ...
    run "${PY[@]}" experiments/exp1c_inference.py             # ~5 s; needs exp1_raw.csv.gz -> exp1c_*
    run "${PY[@]}" experiments/exp1e_ties_pwl.py              # ~16 min; repro check vs exp1_raw.csv.gz -> exp1e_*
}

# Fixed-target recovery, held-out selection, cross-target matrix, imputation, clean-graph diagnostics.
stage_exp1b() {
    run "${PY[@]}" experiments/exp1b_fixed_target.py          # ~13 min; -> results/exp1b/fixed_target_raw.csv.gz
    run "${PY[@]}" experiments/exp1b_fixed_target_analysis.py # ~2 min; -> fixed_target_*, harmonic_fixed_target_reference*
    run "${PY[@]}" experiments/exp1b_small_p_diagnostics.py   # ~1 min; -> small_p_diagnostics_*
    run "${PY[@]}" experiments/exp1c_lono_target.py           # ~5 s; needs exp1c_lono_choices.csv + exp1b per-network -> exp1c_lono_target.csv
    run "${PY[@]}" experiments/exp1h_cross_target.py          # ~3 min (6 workers); needs exp1b raw -> exp1h_*
    run "${PY[@]}" experiments/exp1g_imputation_pipelines.py  # ~20 min; needs exp1b raw -> exp1g_*
}

# Observed-graph perturbation-bootstrap selector.
stage_exp5() {
    run "${PY[@]}" experiments/exp5_selector_revision.py      # ~1.7 h; resumable -> exp5r_candidates.csv, exp5r_misspec.csv, raw_revision/
    run "${PY[@]}" experiments/exp5_selector_analysis.py      # ~1-2 min; -> exp5r_table_main.csv, exp5r_paired.csv, exp5r_target.csv, ...
}

# Reach bounds and certificates.
stage_exp6() {
    run "${PY[@]}" experiments/exp6_bounds_tightness.py       # ~5 min; -> exp6_bounds_tightness.csv, exp6_reach_snr.csv
    run "${PY[@]}" experiments/exp6b_prospective_envelopes.py # ~5.5 min; -> exp6b_*
}

stage_tests() {
    run uv run pytest -q
}

stages=("$@")
if [ ${#stages[@]} -eq 0 ]; then
    stages=(data exp1 exp1b exp5 exp6 tests)
fi
for s in "${stages[@]}"; do
    if ! declare -F "stage_$s" > /dev/null; then
        echo "unknown stage: $s" >&2
        exit 2
    fi
    "stage_$s"
done
