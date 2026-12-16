#!/bin/bash
# Runs every configuration (q-matrix x behavior) with training history, then the comparison
# and the history plots.
#
# Usage: bash run_all.sh
# Options passed to n_runs.py can be changed below (EPOCHS = maximum, early stopping on the
# validation loss with PATIENCE).

# Run from the folder containing this script (the project root), wherever it is called from
cd "$(dirname "$(readlink -f "$0")")" || exit 1

HIDDEN=128
EPOCHS=50     # maximum number of epochs (early stopping usually stops much earlier)
PATIENCE=5     # early stopping: epochs without improvement of the validation loss
RUNS=5         # runs per fold (5 folds -> 25 trainings per model and dataset)

COMMON_ARGS="--hidden=$HIDDEN --epochs=$EPOCHS --patience=$PATIENCE --runs=$RUNS --history"

# Archive previous results so everything is recomputed from scratch
if [ -d results ]; then
    mv results "results_old_$(date +%Y%m%d_%H%M%S)"
fi
mkdir -p results/logs

echo "=========================================="
echo "[0/8] prepare_data (5-fold CV on train, held-out test, q-matrices, behavior)"
echo "=========================================="
python3 prepare_data.py || { echo "prepare_data.py failed"; exit 1; }

# "<q_matrix> <behavior flag>" -> results/<config>/
EXPERIMENTS=(
    "none"
    "spy"
    "piaf"
    "both"
    "none --behavior"
    "spy --behavior"
    "piaf --behavior"
    "both --behavior"
)

FAILED=()
i=0
for exp in "${EXPERIMENTS[@]}"; do
    i=$((i + 1))
    read -r q_matrix behavior <<< "$exp"

    # same naming as n_runs.py
    if [ "$q_matrix" = "none" ]; then config="baseline"; else config="q_matrix_$q_matrix"; fi
    if [ -n "$behavior" ]; then config="${config}_behavior"; fi

    echo "=========================================="
    echo "[$i/${#EXPERIMENTS[@]}] $config"
    echo "=========================================="
    # log of each configuration in results/logs/<config>.log (also shown in the terminal)
    python3 n_runs.py $COMMON_ARGS --q_matrix="$q_matrix" $behavior 2>&1 | tee "results/logs/${config}.log"
    status=${PIPESTATUS[0]}   # exit code of python, not of tee
    if [ "$status" -ne 0 ]; then
        echo "!!! $config failed (see results/logs/${config}.log)"
        FAILED+=("$config")
        continue
    fi

    echo "--- history plots: $config"
    python3 plot_history.py --config="$config" || echo "!!! plot_history.py failed for $config"
    for split in test val; do
        python3 plot_calibration.py --config="$config" --split=$split \
            || echo "!!! plot_calibration.py failed for $config ($split)"
    done
done

echo "=========================================="
echo "Comparison"
echo "=========================================="
python3 n_runs.py --hidden=$HIDDEN --compare | tee results/logs/comparison.log

echo "=========================================="
echo "Done."
echo "  summaries : results/<config>/<Model>_summary.json"
echo "  history   : results/<config>/history/*.json"
echo "  plots     : results/<config>/history/plots/<Model>_history.png"
echo "  calibration: results/<config>/calibration/{reliability,metrics}_{test,val}.png"
echo "  comparison: results/comparison_summary.json"
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "  FAILED    : ${FAILED[*]}"
    exit 1
fi
