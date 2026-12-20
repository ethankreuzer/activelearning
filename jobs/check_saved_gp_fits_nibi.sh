#!/bin/bash
# Only the reload check of test_surrogate_switching_nibi.sh, on the saved files
# of a finished run of that job.
#
#   sbatch jobs/check_saved_gp_fits_nibi.sh <test job id>
#SBATCH --gpus=h100_3g.40gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=0:20:00
#SBATCH --job-name=ampc_check_saved_gps
#SBATCH --account=def-alexhg_gpu
#SBATCH --output=slurm_logs/ampc_check_saved_gps_%j.out
#SBATCH --error=slurm_logs/ampc_check_saved_gps_%j.err

set -uo pipefail
cd /home/ethankrz/activelearning
source .venv/bin/activate
export PYTHONUNBUFFERED=1 WANDB_MODE=offline HF_HUB_OFFLINE=1

RUN_NAME="test-switching-${1:?give the test job id}"

uv run --no-sync python scripts/check_saved_gp_fits.py \
  --expect exact elbo \
  --run-dir "outputs/ampc/single_fidelity_al/${RUN_NAME}" \
  config/ampc/subset_fixed_gp.yaml \
  config/ampc/overrides/null_surrogate.yaml \
  config/ampc/overrides/surrogate_switching.yaml \
  "run_name=${RUN_NAME}" \
  surrogate.switch_above=20000
