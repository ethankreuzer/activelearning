#!/bin/bash
#   sbatch analyze_gp_prediction/job.sh [--smoke]
#SBATCH --partition=long
#SBATCH --gres=gpu:a100l:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --job-name=gp_prediction
#SBATCH --output=analyze_gp_prediction/slurm_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
git rev-parse HEAD
uv run --no-sync python "analyze_gp_prediction/${SCRIPT:-measure.py}" "$@"
