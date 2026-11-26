#!/bin/bash
# Local (no-SLURM) driver: sequentially tune every (model, dataset) cell of the
# paper's full benchmark table (Table 11). Each tune.py invocation resumes from
# its Optuna journal log in results/.
#
# For one job per (model, dataset, seed), use the cluster scripts:
# scripts/generate_cluster_config.py + scripts/submit_cluster_jobs.sh.
#
# Usage:
#   bash scripts/tune_all.sh            # all 11 models x 27 datasets
#   bash scripts/tune_all.sh XGB_bb     # one model across all 27 datasets
#
# SPLIT_SEEDS sets the outer 80/20 split seeds (space separated). The recorded
# results use the single split seed 42.
#   SPLIT_SEEDS="42 0 1 2 3" bash scripts/tune_all.sh

set -e
cd "$(dirname "$0")/.."

# The 27 CTR 23 datasets of the paper: n * p <= 480,000, Moneyball excluded.
TASK_IDS=(
  361618  # forest_fires
  361619  # student_performance_por
  361617  # energy_efficiency
  361622  # cars
  361621  # QSAR_fish_toxicity
  361237  # concrete_compressive_strength
  361264  # socmob
  361244  # solar_flare
  361243  # geographical_origin_of_music
  361235  # airfoil_self_noise
  361236  # auction_verification
  361623  # space_ga
  361234  # abalone
  361249  # white_wine
  361250  # red_wine
  361258  # kin8nm
  361256  # cpu_activity
  361259  # pumadyn32nh
  361267  # brazilian_houses
  361251  # grid_stability
  361260  # miami_housing
  361255  # california_housing
  361247  # naval_propulsion_plant
  361261  # cps88wages
  361269  # health_insurance
  361241  # physiochemical_protein
  361266  # kings_county
)

MODELS=(EBM LGBM_interp XGB_interp SepALS_r2 SepALS_r10 TSL_1product TSL_R2 TSL_R10 LGBM_bb RF_bb XGB_bb)

if [ $# -ge 1 ]; then
  MODELS=("$1")
fi

read -r -a SEEDS <<< "${SPLIT_SEEDS:-42}"

for model in "${MODELS[@]}"; do
  for tid in "${TASK_IDS[@]}"; do
    echo "=== model=${model}  task_id=${tid}  split_seeds=${SEEDS[*]} ==="
    python scripts/tune.py --model "$model" --task-id "$tid" \
      --split-seeds "${SEEDS[@]}" || echo "  (failed, continuing)"
  done
done
