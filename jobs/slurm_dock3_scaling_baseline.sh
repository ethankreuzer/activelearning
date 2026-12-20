#!/bin/bash
# Baseline and report for jobs/slurm_dock3_scaling_test.sh: dock the same
# molecules in one 48-worker task, then compare against the 4-task array.
# See that script's header for how to submit the pair.

#SBATCH --cpus-per-task=48
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --job-name=slurmdock_baseline
#SBATCH --account=def-mailhoto_cpu
#SBATCH --output=slurm_logs/slurmdock_baseline_%j.out
#SBATCH --error=slurm_logs/slurmdock_baseline_%j.err

set -euo pipefail

RUN_NAME="${1:?usage: slurm_dock3_scaling_baseline.sh <run_name> <parent_job_id>}"
PARENT_JOB_ID="${2:?usage: slurm_dock3_scaling_baseline.sh <run_name> <parent_job_id>}"

cd /home/ethankrz/activelearning
source .venv/bin/activate
export PYTHONUNBUFFERED=1

uv run --no-sync python scripts/slurm_dock3_scaling_report.py \
  "outputs/ampc/single_fidelity_al/${RUN_NAME}" "${PARENT_JOB_ID}"
