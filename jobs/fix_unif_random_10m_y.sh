#!/bin/bash
# Recompute y for the 10M uniform-random AmpC subset from the correct pProp
# (ampc_full_scores_1p7b.df) and the fitted pProp -> y model. Streams ~700 MB
# CSV + a 145 MB gzip row by row; memory stays small. No GPU.
#
#   sbatch jobs/fix_unif_random_10m_y.sh
#
# Output (under data/, gitignored): 10M_unif_random_subset_fixed_y.csv plus a
# .json summary. Read the summary's old_pipeline_vs_existing_y_max_abs_diff
# before using the new y: it should be ~0.
#SBATCH --cpus-per-task=1
#SBATCH --mem=4000M
#SBATCH --time=1:00:00
#SBATCH --job-name=fix_10m_y
#SBATCH --account=def-yvesbrun_cpu
#SBATCH --output=slurm_logs/fix_10m_y_%j.out
#SBATCH --error=slurm_logs/fix_10m_y_%j.err
cd /home/ethankrz/activelearning

source .venv/bin/activate

export PYTHONUNBUFFERED=1

uv run --no-sync python scripts/fix_unif_random_10m_y.py
