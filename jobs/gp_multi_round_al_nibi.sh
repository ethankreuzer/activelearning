#!/bin/bash
# Multi-round active learning on Nibi with a GP surrogate refitted every round.
# THE GP RERUN. Decisions and their reasons: GP_MULTI_ROUND_AL_RERUN.md.
# Every setting is in config/ampc/gp_multi_round_al_{exact,variational}.yaml.
#
#   sbatch jobs/gp_multi_round_al_nibi.sh <exactgp|elbo|pll> <run_name> [rounds docks] [key=value ...]
#   sbatch jobs/gp_multi_round_al_nibi.sh exactgp gpal-exactgp-s42
#   sbatch jobs/gp_multi_round_al_nibi.sh elbo gpal-elbo-s42
#   sbatch jobs/gp_multi_round_al_nibi.sh pll gpal-pll-smoke 2 1000
#
# ROUNDS AND DOCKS DEFAULT TO THE REAL RUN'S SHAPE and need not be passed:
# ExactGP 10 rounds x 5,000 docks, ELBO and PLL 15 x 20,000. Pass both to
# shorten a run for a smoke test. The three arms are deliberately NOT the same
# shape -- only ExactGP has a 40,000-row fit ceiling -- so they are not
# comparable arm for arm; see the config's budget block.
#
# WHAT IS THE SAME IN ALL THREE: K = 300, RTB, "." blocked, a 200,000-molecule
# pool capped at 500,000 attempts, and diverse-greedy dock selection at a 0.7
# Tanimoto limit with NO stratified part. beta, the log-score floor and the
# starting log_z are rederived every round from the prior set, so nothing here
# calibrates them per surrogate.
#
# TO CONTINUE a run that crashed or ran out of time, submit the same command
# again. Finished rounds and the round's generated pool are kept. Each round is
# docked as one Slurm array of CPU jobs, so a run that dies while docking docks
# that round again.
#
# W&B is offline here. A continued run writes a second offline directory with
# the same run id; sync them in order with the command printed at the end.
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=80G
#SBATCH --time=3-00:00:00
#SBATCH --job-name=gp_multi_round_al
#SBATCH --account=def-mailhoto_gpu
#SBATCH --output=slurm_logs/gp_multi_round_al_%j.out
#SBATCH --error=slurm_logs/gp_multi_round_al_%j.err
set -euo pipefail

usage="usage: sbatch jobs/gp_multi_round_al_nibi.sh <exactgp|elbo|pll> <run_name> [rounds docks] [key=value ...]"
if [[ $# -lt 2 ]]; then echo "${usage}" >&2; exit 2; fi
ARM="$1"; RUN_NAME="$2"; shift 2
if [[ ! "${RUN_NAME}" =~ ^[A-Za-z0-9._-]+$ ]]; then echo "${usage}" >&2; exit 2; fi

# The arm decides the config, the objective and the run's shape. ExactGP fits at
# most 40,000 rows, so it docks 5,000 a round for 10 rounds and its surrogate
# pivots to a 40,000-row subset once the archive passes that; the variational
# arms have no ceiling and fit the whole archive, so they dock 20,000 for 15.
case "${ARM}" in
  exactgp)
    CONFIG="config/ampc/gp_multi_round_al_exact.yaml"
    ARM_OVERRIDES=()
    DEFAULT_ROUNDS=10; DEFAULT_DOCKS=5000
    ;;
  elbo)
    CONFIG="config/ampc/gp_multi_round_al_variational.yaml"
    ARM_OVERRIDES=("surrogate.training_params.variational_objective=VariationalELBO")
    DEFAULT_ROUNDS=15; DEFAULT_DOCKS=20000
    ;;
  pll)
    CONFIG="config/ampc/gp_multi_round_al_variational.yaml"
    ARM_OVERRIDES=("surrogate.training_params.variational_objective=PredictiveLogLikelihood")
    DEFAULT_ROUNDS=15; DEFAULT_DOCKS=20000
    ;;
  *)
    echo "${usage}" >&2; exit 2
    ;;
esac

# Rounds and docks are optional, and must be given together: passing only one
# would silently keep the other arm-default and run a shape nobody chose.
ROUNDS="${DEFAULT_ROUNDS}"; DOCKS="${DEFAULT_DOCKS}"
if [[ $# -ge 1 && "$1" =~ ^[1-9][0-9]*$ ]]; then
  if [[ $# -lt 2 || ! "$2" =~ ^[1-9][0-9]*$ ]]; then
    echo "Pass rounds and docks together, or neither. ${usage}" >&2; exit 2
  fi
  ROUNDS="$1"; DOCKS="$2"; shift 2
fi

cd "${AL_REPO:-${HOME}/activelearning}"

# The archive's start set, the prior sample the reward calibration rescores
# every round, the feature stores that keep both off the live encoder, and the
# encoder itself. None is in git.
for required in "${CONFIG}" \
  data/ampc_svgpscale_20000.csv \
  data/ampc_val_screen_232k_labelled.csv \
  cache/ampc/exact_dkl_top_n/gp_molformer_set.smiles.txt \
  cache/ampc/exact_dkl_top_n/gp_molformer_set.npy \
  cache/ampc/s3gfn_minimol_ampc_fingerprints.npy \
  cache/ampc/s3gfn_minimol_ampc_fingerprints.smiles.txt \
  minimol_ampc_encoder/model/final.pt \
  ampc_hitrate_fits/data/ampc_full_scores_1p7b.df; do
  if [[ ! -e "${required}" ]]; then
    echo "Missing ${required}." >&2
    echo "This run refits the GP every round and rescores the fixed prior sample" >&2
    echo "to rederive beta, the floor and log_z, so the start set, the prior" >&2
    echo "sample, its features and the MiniMol encoder must all be present." >&2
    exit 2
  fi
done

OUTPUT_DIR="outputs/ampc/gp_multi_round_al/${RUN_NAME}"
mkdir -p "${OUTPUT_DIR}" slurm_logs
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
export WANDB_MODE="${WANDB_MODE:-offline}" WANDB_DIR="${OUTPUT_DIR}"
export WANDB_RUN_ID="${RUN_NAME}" WANDB_RESUME=allow

echo "arm        ${ARM}   (${CONFIG})"
echo "shape      ${ROUNDS} round(s) x ${DOCKS} dock(s)   budget $((ROUNDS * DOCKS))"
echo "output     ${OUTPUT_DIR}"

.venv/bin/python scripts/run_with_sigterm_flush.py "${CONFIG}" \
  "run_name=${RUN_NAME}" "${ARM_OVERRIDES[@]}" \
  "budget.max_rounds=${ROUNDS}" "budget.schedule.value=${DOCKS}" \
  "budget.available_budget=$((ROUNDS * DOCKS))" "$@"

FINISHED="$(find "${OUTPUT_DIR}/checkpoint" -name finished.pkl | wc -l)"
echo "${FINISHED} of ${ROUNDS} round(s) finished. Outputs in ${OUTPUT_DIR}."
if [[ "${FINISHED}" -lt "${ROUNDS}" ]]; then echo "Submit the same command again to continue."; fi
echo "Sync from a login node: for d in ${OUTPUT_DIR}/wandb/offline-run-*; do wandb sync --append \"\$d\"; done"
