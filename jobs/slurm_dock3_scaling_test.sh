#!/bin/bash
# One active-learning round that docks through SlurmDock3Oracle:
# 2,500 policy steps, 2,000 docks split over 4 array tasks of 48 workers.
# Submit the single-task baseline after it, with a dependency:
#
#   cd ~/activelearning
#   RUN=slurmdock-4x48-2000dock-seed42
#   PARENT=$(sbatch --parsable jobs/slurm_dock3_scaling_test.sh $RUN)
#   sbatch --dependency=afterok:$PARENT --kill-on-invalid-dep=yes \
#     jobs/slurm_dock3_scaling_baseline.sh $RUN $PARENT
#
# The parent needs no docking cores: it only waits while the array runs.

#SBATCH --gpus=h100_3g.40gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=slurmdock_al_test
#SBATCH --account=def-alexhg_gpu
#SBATCH --output=slurm_logs/slurmdock_al_test_%j.out
#SBATCH --error=slurm_logs/slurmdock_al_test_%j.err

set -euo pipefail

RUN_NAME="${1:?usage: sbatch jobs/slurm_dock3_scaling_test.sh <run_name>}"

cd /home/ethankrz/activelearning
source .venv/bin/activate

export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1   # compute nodes have no internet

OUTPUT_DIR="outputs/ampc/single_fidelity_al/${RUN_NAME}"
if [[ -e "${OUTPUT_DIR}" ]]; then
  echo "${OUTPUT_DIR} already exists; pick another run_name." >&2
  exit 2
fi
mkdir -p "${OUTPUT_DIR}"

export WANDB_MODE=offline
export WANDB_DIR="${OUTPUT_DIR}"
export WANDB_NOTES="One-round test of SlurmDock3Oracle inside active learning: 2,500 S3-GFN steps, 2,000 docks over 4 array tasks x 48 workers."

# A 20,000-molecule pool keeps generation and scoring short while leaving far
# more eligible molecules than the 2,000 docked.
uv run --no-sync python scripts/run_with_sigterm_flush.py \
  config/ampc/subset_fixed_gp.yaml \
  config/ampc/overrides/slurm_dock3_scaling_test.yaml \
  "run_name=${RUN_NAME}" \
  budget.max_rounds=1 \
  budget.schedule.value=2000 \
  budget.available_budget=2000 \
  sampler.n_train_steps=2500 \
  sampler.n_samples=20000
