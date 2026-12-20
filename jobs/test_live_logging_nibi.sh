#!/bin/bash
# Regression tests for the mid-round live logging change: logger step
# clamping, the S3-GFN config field, and the AL loop wiring.
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0:30:00
#SBATCH --job-name=ampc_test_live_logging
#SBATCH --account=def-yvesbrun_cpu
#SBATCH --output=slurm_logs/ampc_test_live_logging_%j.out
#SBATCH --error=slurm_logs/ampc_test_live_logging_%j.err

set -euo pipefail
cd /home/ethankrz/activelearning
source .venv/bin/activate
export PYTHONUNBUFFERED=1 WANDB_MODE=offline

uv run --no-sync python -m pytest \
  tests/logger tests/sampler/s3gfn tests/test_active_learning.py \
  tests/test_config_unions.py tests/test_config_compatibility.py -q
