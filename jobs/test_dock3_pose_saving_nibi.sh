#!/bin/bash
# Unit tests for pose saving, then a real DOCK3 check on 30 molecules docked
# twice (all poses vs INDOCK's -80 cutoff). See scripts/dock3_pose_check.py.
#
#   sbatch jobs/test_dock3_pose_saving_nibi.sh
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --job-name=ampc_test_dock3_poses
#SBATCH --account=def-yvesbrun_cpu
#SBATCH --output=slurm_logs/ampc_test_dock3_poses_%j.out
#SBATCH --error=slurm_logs/ampc_test_dock3_poses_%j.err

set -uo pipefail
cd /home/ethankrz/activelearning
source .venv/bin/activate
export PYTHONUNBUFFERED=1 WANDB_MODE=offline HF_HUB_OFFLINE=1

echo "=== unit tests ==="
uv run --no-sync python -m pytest \
  tests/applications/molecules/test_dock3_poses.py \
  tests/applications/molecules/test_dock3_oracle.py \
  tests/applications/molecules/test_slurm_dock3_oracle.py \
  tests/oracle \
  tests/test_active_learning.py \
  tests/test_run_writer.py \
  tests/test_stage_records.py \
  tests/test_example_configs.py \
  -q -rfE
unit=$?

echo "=== real docking check ==="
uv run --no-sync python scripts/dock3_pose_check.py \
  --config config/ampc/subset_fixed_gp.yaml \
  --observations outputs/ampc/single_fidelity_al/sf-10round-5000dock-5000steps-seed42/artifacts/oracle/general/round_0001/oracle_query_observations.csv \
  --output-dir "/scratch/ethankrz/activelearning/diag/dock3_pose_check_${SLURM_JOB_ID}"
docking=$?

echo "unit exit=${unit} docking exit=${docking}"
exit $(( unit || docking ))
