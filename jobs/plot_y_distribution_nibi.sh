#!/bin/bash
# Plot the y distribution of the 10M uniform random subset, with the tail made
# visible. Writes analyze_archive_diversity/results/y_distribution_10M.png; the
# tail counts are also printed to the .out log.
#
#   sbatch jobs/plot_y_distribution_nibi.sh
#   sbatch jobs/plot_y_distribution_nibi.sh --tail-min 0.3
#
# Cost: one pass over the 693 MB CSV's y column plus a sort, a minute or two
# on one core.
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0:15:00
#SBATCH --job-name=ampc_plot_y_distribution
#SBATCH --account=def-yvesbrun_cpu
#SBATCH --output=slurm_logs/ampc_plot_y_distribution_%j.out
#SBATCH --error=slurm_logs/ampc_plot_y_distribution_%j.err

set -euo pipefail

cd /home/ethankrz/activelearning
source .venv/bin/activate
export PYTHONUNBUFFERED=1

uv run --no-sync python analyze_archive_diversity/plot_y_distribution.py "$@"
