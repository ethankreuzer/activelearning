#!/bin/bash
# GPU check of the MC-dropout MiniMol surrogate (scripts/minimol_ucb_surrogate_check.py).
# Needs the outputs of jobs/minimol_ucb_parity_mila.sh.
#SBATCH --job-name=minimol_surrogate_check
#SBATCH --partition=main
#SBATCH --gres=gpu:a100l:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=1:00:00
#SBATCH --output=slurm_logs/minimol_surrogate_check_%j.out
set -euo pipefail
cd "${HOME}/activelearning"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
"${HOME}/finetune_minimol/.venv/bin/python" scripts/minimol_ucb_surrogate_check.py reference
.venv/bin/python scripts/minimol_ucb_surrogate_check.py check
