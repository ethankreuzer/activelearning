#!/bin/bash
# The scored prior set and noise fit shared by all MiniMol ladder arms (scripts/minimol_ucb_prior.py).
#SBATCH --job-name=minimol_ucb_prior
#SBATCH --partition=main
#SBATCH --gres=gpu:a100l:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=slurm_logs/minimol_ucb_prior_%j.out
set -euo pipefail
cd "${HOME}/activelearning"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
.venv/bin/python scripts/minimol_ucb_prior.py --out outputs/ampc/k_ladder_minimol/prior
