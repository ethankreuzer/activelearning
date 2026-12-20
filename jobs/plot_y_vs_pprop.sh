#!/bin/bash
# Plot y against pProp for the fitted hit-rate model. ~1.8k model calls: seconds.
#
#   sbatch jobs/plot_y_vs_pprop.sh
#
# Output: outputs/y_vs_pprop.png
#SBATCH --cpus-per-task=1
#SBATCH --mem=1000M
#SBATCH --time=0:05:00
#SBATCH --job-name=y_vs_pprop
#SBATCH --account=def-yvesbrun_cpu
#SBATCH --output=slurm_logs/y_vs_pprop_%j.out
#SBATCH --error=slurm_logs/y_vs_pprop_%j.err
cd /home/ethankrz/activelearning

source .venv/bin/activate

export PYTHONUNBUFFERED=1

uv run --no-sync python scripts/plot_y_vs_pprop.py
