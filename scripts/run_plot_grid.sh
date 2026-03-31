#!/usr/bin/env bash
set -euo pipefail

SEQ_LIST=${1:-"16,32"}
PDROP_LIST=${2:-"0.0,0.5,0.8"}
METRIC=${3:-reward}
RESULTS_DIR=${RESULTS_DIR:-/home/ubuntu/stu_data/wszhuan_projects/S4RL/results}
#OUT=${OUT:-"${RESULTS_DIR}/grid_L${SEQ_LIST}_P${PDROP_LIST}_${METRIC}"}
OUT=${OUT:-"${RESULTS_DIR}/grid_${METRIC}"}

python3 utils/plot_training_grid.py --seqs "${SEQ_LIST}" --pdrops "${PDROP_LIST}" \
    --metric "${METRIC}" --results "${RESULTS_DIR}" --out "${OUT}" --smooth 0.99
echo "Done. Output: ${OUT}.png and ${OUT}.pdf"
