#!/bin/bash
# Multi-round single-fidelity active learning with one of the three surrogates of
# FINAL_GPs.md, docking through Slurm CPU arrays.
#
#   sbatch jobs/surrogate_al_nibi.sh <exact|elbo|switching> <run_name> [key=value ...]
#
# 10 rounds of 5,000 docks. Later arguments override the config. There is no
# resume: a run that dies is rerun from round 0 under a new name. Finished rounds
# stay on disk.
#
# The full H100 is for the ExactGP fit at 40,000 rows. Docking runs in the
# arrays, so this job needs few CPUs.
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=48:00:00
#SBATCH --job-name=surrogate_al
#SBATCH --account=def-alexhg_gpu
#SBATCH --output=slurm_logs/surrogate_al_%j.out
#SBATCH --error=slurm_logs/surrogate_al_%j.err

set -euo pipefail

USAGE="usage: sbatch jobs/surrogate_al_nibi.sh <exact|elbo|switching> <run_name> [key=value ...]"
SURROGATE="${1:?${USAGE}}"
RUN_NAME="${2:?${USAGE}}"
shift 2

CONFIGS=(config/ampc/subset_fixed_gp.yaml)
case "${SURROGATE}" in
  exact)
    MODEL="ExactGP, fitted to at most 40,000 rows (a stratified FPS subset once the archive is larger); reward calibration K=250."
    ;;
  elbo)
    CONFIGS+=(config/ampc/overrides/null_surrogate.yaml config/ampc/overrides/surrogate_elbo.yaml)
    MODEL="Variational GP (ELBO), fitted to the whole archive every round; reward calibration K=300."
    ;;
  switching)
    CONFIGS+=(config/ampc/overrides/null_surrogate.yaml config/ampc/overrides/surrogate_switching.yaml)
    MODEL="ExactGP (K=250) while the archive has at most 40,000 rows, then the variational GP (ELBO, K=300); every fit uses the whole archive."
    ;;
  *)
    echo "${USAGE}" >&2
    exit 2
    ;;
esac
CONFIGS+=(config/ampc/overrides/slurm_dock3.yaml)

cd /home/ethankrz/activelearning
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1   # compute nodes have no internet

OUTPUT_DIR="outputs/ampc/single_fidelity_al/${RUN_NAME}"
if [[ -e "${OUTPUT_DIR}" ]]; then
  echo "${OUTPUT_DIR} already exists; pick another run_name." >&2
  exit 2
fi
mkdir -p "${OUTPUT_DIR}" slurm_logs

# Offline here; sync from a login node.
export WANDB_MODE=offline
export WANDB_DIR="${OUTPUT_DIR}"
export WANDB_NOTES="Single-fidelity active learning, 10 rounds of 5,000 docks through Slurm, one of three runs that differ in the surrogate and its reward calibration K. Surrogate: ${MODEL} Frozen MiniMol features, starting from data/ampc_svgpscale_20000.csv, refitted from scratch every round."
printf '%s\n' "${WANDB_NOTES}" > "${OUTPUT_DIR}/run_description.txt"

uv run --no-sync python scripts/run_with_sigterm_flush.py \
  "${CONFIGS[@]}" \
  "run_name=${RUN_NAME}" \
  budget.max_rounds=10 \
  budget.schedule.value=5000 \
  budget.available_budget=50000 \
  "$@"

echo
echo "Done. Outputs in ${OUTPUT_DIR}."
echo "Sync from a login node with:"
echo "  wandb sync ${OUTPUT_DIR}/wandb/offline-run-*"
