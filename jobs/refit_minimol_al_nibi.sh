#!/bin/bash
# Multi-round active learning on Nibi with a MiniMol surrogate retrained from scratch every round.
# Every setting is in config/ampc/refit_minimol_al.yaml.
#
#   sbatch jobs/refit_minimol_al_nibi.sh <run_name> <model> <K> <rounds> <docks_per_round> [key=value ...]
#   sbatch jobs/refit_minimol_al_nibi.sh test-smart47 smart47 1000 2 1000
#
# TO CONTINUE a run that crashed or ran out of time, submit the same command again. Finished rounds,
# a finished refit and the round's generated pool are kept. Each round is docked as one Slurm array
# of CPU jobs, so a run that dies while docking docks that round again.
#
# The first run also builds the graphs of the base set in cache/minimol_refit/ (about 5 GB).
# W&B is offline here. A continued run writes a second offline directory with the same run id;
# sync them in order with the command printed at the end.
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=80G
#SBATCH --time=48:00:00
#SBATCH --job-name=refit_minimol_al
#SBATCH --account=def-alexhg_gpu
#SBATCH --output=slurm_logs/refit_minimol_al_%j.out
#SBATCH --error=slurm_logs/refit_minimol_al_%j.err
set -euo pipefail

usage="usage: sbatch jobs/refit_minimol_al_nibi.sh <run_name> <smart47|decent53|unique55> <K> <rounds> <docks_per_round> [key=value ...]"
if [[ $# -lt 5 ]]; then echo "${usage}" >&2; exit 2; fi
RUN_NAME="$1"; MODEL="$2"; K="$3"; ROUNDS="$4"; DOCKS="$5"; shift 5
if [[ ! "${RUN_NAME}" =~ ^[A-Za-z0-9._-]+$ || ! "${K}" =~ ^[0-9]+$ \
      || ! "${ROUNDS}" =~ ^[1-9][0-9]*$ || ! "${DOCKS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "${usage}" >&2; exit 2
fi

cd "${AL_REPO:-${HOME}/activelearning}"
for required in "config/ampc/minimol_refit/${MODEL}.yaml" "data/minimol_refit/models/${MODEL}.pt" \
  data/minimol_refit/{train,val,report,report_y}.csv data/minimol_refit/meta.json \
  data/ampc_svgpscale_300000.csv cache/ampc/exact_dkl_top_n/gp_molformer_set.smiles.txt \
  minimol_ampc_encoder/minimol_ampc/trunk.py ampc_hitrate_fits/data/ampc_full_scores_1p7b.df; do
  if [[ ! -e "${required}" ]]; then echo "Missing ${required}." >&2; exit 2; fi
done

OUTPUT_DIR="outputs/ampc/refit_minimol_al/${RUN_NAME}"
mkdir -p "${OUTPUT_DIR}" slurm_logs
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
export WANDB_MODE="${WANDB_MODE:-offline}" WANDB_DIR="${OUTPUT_DIR}"
export WANDB_RUN_ID="${RUN_NAME}" WANDB_RESUME=allow

.venv/bin/python scripts/run_with_sigterm_flush.py config/ampc/refit_minimol_al.yaml \
  "run_name=${RUN_NAME}" "model=${MODEL}" "sampler.reward_calibration.k=${K}" \
  "budget.max_rounds=${ROUNDS}" "budget.schedule.value=${DOCKS}" \
  "budget.available_budget=$((ROUNDS * DOCKS))" "$@"

FINISHED="$(find "${OUTPUT_DIR}/checkpoint" -name finished.pkl | wc -l)"
echo "${FINISHED} of ${ROUNDS} round(s) finished. Outputs in ${OUTPUT_DIR}."
if [[ "${FINISHED}" -lt "${ROUNDS}" ]]; then echo "Submit the same command again to continue."; fi
echo "Sync from a login node: for d in ${OUTPUT_DIR}/wandb/offline-run-*; do wandb sync --append \"\$d\"; done"
