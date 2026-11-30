#!/bin/bash
# Unit tests, then a short real run of the switching surrogate: 2 rounds with
# switch_above=20000, the size of the start set, so round 1 fits ExactGP and
# round 2 fits ELBO. Docks through SlurmDock3Oracle. The policy is trained for
# only 200 steps, so its molecules are not meaningful. Ends by reloading both
# saved GPs and comparing their predictions with the run's.
#
#   sbatch jobs/test_surrogate_switching_nibi.sh
#SBATCH --gpus=h100_3g.40gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=1:30:00
#SBATCH --job-name=ampc_test_switching
#SBATCH --account=def-alexhg_gpu
#SBATCH --output=slurm_logs/ampc_test_switching_%j.out
#SBATCH --error=slurm_logs/ampc_test_switching_%j.err

set -uo pipefail
cd /home/ethankrz/activelearning
source .venv/bin/activate
export PYTHONUNBUFFERED=1 WANDB_MODE=offline HF_HUB_OFFLINE=1

echo "=== unit tests ==="
uv run --no-sync python -m pytest \
  tests/test_surrogate_switching.py \
  tests/surrogate/test_variational_gp.py \
  tests/surrogate/test_training_subset.py \
  tests/surrogate/test_fixed_feature_gp.py \
  tests/sampler \
  tests/test_active_learning.py \
  tests/test_diagnostics.py \
  tests/test_stage_records.py \
  tests/test_run_writer.py \
  tests/test_example_configs.py \
  tests/test_config_unions.py \
  tests/test_dataset_mode_switch.py \
  tests/test_subset_fixed_gp_config.py \
  tests/test_wandb_record.py \
  -q -rfE
unit=$?

echo "=== switching run ==="
RUN_NAME="test-switching-${SLURM_JOB_ID}"
OUTPUT_DIR="outputs/ampc/single_fidelity_al/${RUN_NAME}"
mkdir -p "${OUTPUT_DIR}"
export WANDB_DIR="${OUTPUT_DIR}"

ARGS=(
  config/ampc/subset_fixed_gp.yaml
  config/ampc/overrides/null_surrogate.yaml
  config/ampc/overrides/surrogate_switching.yaml
  config/ampc/overrides/slurm_dock3_scaling_test.yaml
  "run_name=${RUN_NAME}"
  surrogate.switch_above=20000
  budget.max_rounds=2
  budget.schedule.value=200
  budget.available_budget=400
  sampler.n_train_steps=200
  sampler.n_samples=4000
  sampler.min_pool_size=500
  oracle.num_array_tasks=2
  oracle.max_parallel_tasks=2
  oracle.num_workers=16
  # Below this job's time limit, so a docking array stuck in the queue is
  # cancelled and reported while there is still time to finish.
  oracle.max_wait=2400
)
uv run --no-sync python scripts/run_with_sigterm_flush.py "${ARGS[@]}"
run=$?

echo "=== reload the saved GPs ==="
uv run --no-sync python scripts/check_saved_gp_fits.py \
  --expect exact elbo --run-dir "${OUTPUT_DIR}" "${ARGS[@]}"
reload=$?

echo "=== what each round used ==="
grep -h "Surrogate switch\|S3-GFN reward calibrated" \
  "slurm_logs/ampc_test_switching_${SLURM_JOB_ID}".{out,err}
ls -l "${OUTPUT_DIR}/training_subsets" "${OUTPUT_DIR}"/artifacts/oracle/general/round_*/

echo "unit exit=${unit} run exit=${run} reload exit=${reload}"
exit $(( unit || run || reload ))
