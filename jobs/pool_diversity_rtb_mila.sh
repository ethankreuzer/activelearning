#!/bin/bash
# As jobs/pool_diversity_mila.sh, but for the RTB / "." blocked arms (*_nodot-rtb), which the
# default glob in scripts/pool_diversity.py does not match. Writes <arm>/pool_diversity_round_0001.npz.
#   sbatch jobs/pool_diversity_rtb_mila.sh
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=3:00:00
#SBATCH --job-name=ampc_pool_div_rtb
#SBATCH --output=slurm_logs/ampc_pool_div_rtb_%j.out
#SBATCH --error=slurm_logs/ampc_pool_div_rtb_%j.err
set -euo pipefail
cd /home/mila/k/kreuzere/activelearning
PYTHONUNBUFFERED=1 .venv/bin/python scripts/pool_diversity.py \
  $(ls -d outputs/ampc/k_ladder/kladder_*_steps5000_nodot-rtb)
