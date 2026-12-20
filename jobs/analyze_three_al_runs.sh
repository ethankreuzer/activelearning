#!/bin/bash
# Explain the per-round hit yield of the three surrogate AL runs.
#
#   sbatch jobs/analyze_three_al_runs.sh [extra args for the script ...]
#
# Single core: RDKit over the ~110k docked molecules and the 232k validation set
# is the only real cost, roughly 15 minutes. Reading the 22 scored_samples.csv
# files is I/O, not compute. One hour is a generous ceiling.
#
# def-yvesbrun_cpu is the CPU account with the most fairshare headroom as of
# 2026-11-30 (group LevelFS 21.4 against 0.65 for def-mailhoto_cpu, which the
# docking arrays have been drawing down).
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --job-name=analyze_three_al_runs
#SBATCH --account=def-yvesbrun_cpu
#SBATCH --output=slurm_logs/analyze_three_al_runs_%j.out
#SBATCH --error=slurm_logs/analyze_three_al_runs_%j.err

set -euo pipefail

cd /home/ethankrz/activelearning
source .venv/bin/activate
export PYTHONUNBUFFERED=1
mkdir -p slurm_logs analyze_three_al_runs

uv run --no-sync python scripts/analyze_three_al_runs.py "$@"

echo
echo "Done. Outputs in analyze_three_al_runs/."
