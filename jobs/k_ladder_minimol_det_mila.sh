#!/bin/bash
# One arm of the K ladder with the deterministic MiniMol surrogate, without docking: one
# active-learning round training the S3-GFN policy on the greedy score g(pProp) of a frozen
# surrogate, generating its pool, and stopping. Same experiment as jobs/k_ladder_mila.sh (the
# GP arms): only the surrogate and its score change, and both seeds are really set.
#
#   sbatch jobs/k_ladder_minimol_det_mila.sh <smart47|decent53|unique55> <K> <seed> [overrides...]
#   DRY_RUN=1 bash jobs/k_ladder_minimol_det_mila.sh smart47 300 42
#   SMOKE=1 sbatch jobs/k_ladder_minimol_det_mila.sh smart47 300 42    # 100 steps, 2,000 pool
#
# DESALT=1 is the DEFAULT here (a multi-fragment generation is reduced to its largest fragment),
# as in the desalted PLL arms and the earlier MiniMol ladders. The ExactGP and ELBO arms rejected
# such molecules instead, so their validity is not directly comparable; DESALT=0 matches them.
#
# Needs jobs/minimol_det_prior_mila.sh to have run for the model: beta and the floor come from
# outputs/ampc/k_ladder_minimol_det/prior/<model>/eval/gp_molformer_set.csv, K = R(p99)/R(median)
# of the log score, floor = its 5th percentile. jobs/submit_minimol_det.sh runs the stages.
#SBATCH --partition=main
#SBATCH --gres=gpu:a100l:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --job-name=ampc_klm_det
#SBATCH --output=slurm_logs/ampc_klm_det_%j.out
#SBATCH --error=slurm_logs/ampc_klm_det_%j.err

set -euo pipefail

USAGE="usage: sbatch jobs/k_ladder_minimol_det_mila.sh <smart47|decent53|unique55> <K> <seed> [extra Hydra-style overrides...]"
MODEL="${1:-}"
K="${2:-}"
SEED="${3:-}"
if [[ ! "${MODEL}" =~ ^(smart47|decent53|unique55)$ || ! "${K}" =~ ^[0-9]*\.?[0-9]+$ || ! "${SEED}" =~ ^[0-9]+$ ]]; then
  echo "${USAGE}" >&2
  exit 2
fi

SMOKE="${SMOKE:-0}"
N_TRAIN_STEPS=5000
N_SAMPLES=100000
if [[ "${SMOKE}" == "1" ]]; then
  N_TRAIN_STEPS=100
  N_SAMPLES=2000
fi
MAX_GENERATION_ATTEMPTS="${MAX_GENERATION_ATTEMPTS:-500000}"
TRANSFORM="power"
LOSS="vargrad"
WANDB_PROJECT="thesis-ampc-k-ladder"

cd "${HOME}/activelearning"

BASE_CONFIG="config/ampc/reward_shape_minimol_det.yaml"
PRIOR_DIR="${PRIOR_ROOT:-outputs/ampc/k_ladder_minimol_det/prior}/${MODEL}"
EVAL_CSV="${PRIOR_DIR}/eval/gp_molformer_set.csv"
CONFIG_ID="$(python3 -c "import json,sys; print(json.load(open('config/ampc/minimol_det_models.json'))[sys.argv[1]]['config_id'])" "${MODEL}")"
CHECKPOINT="${CHECKPOINT:-${HOME}/finetune_minimol/outputs/surrogate_pprop_v1/al_models/${CONFIG_ID}/seed0/final.pt}"
DESALT="${DESALT:-1}"
if [[ ! "${DESALT}" =~ ^[01]$ ]]; then
  echo "DESALT must be 0 or 1, got '${DESALT}'." >&2
  exit 2
fi
SURROGATE_LABEL="minimol-det-${MODEL}"
DESALT_SUFFIX=""
DESALT_TAG=""
DESALT_BOOL="false"
DESALT_NOTE=""
if [[ "${DESALT}" == "1" ]]; then
  DESALT_SUFFIX="-desalt"
  DESALT_TAG=",desalt"
  DESALT_BOOL="true"
  SURROGATE_LABEL="${SURROGATE_LABEL}${DESALT_SUFFIX}"
  DESALT_NOTE="DESALTING IS ON: a multi-fragment generation is reduced to its largest fragment, which is scored and trained on; the salted trajectory goes to the negative buffer. Validity, reject counts and yield are not comparable with reject-only arms. "
fi
ARM="kladder_${SURROGATE_LABEL}_K${K}_s${SEED}_steps${N_TRAIN_STEPS}"
ARM_SUFFIX="${ARM_SUFFIX:-}"
if [[ -n "${ARM_SUFFIX}" && ! "${ARM_SUFFIX}" =~ ^_[A-Za-z0-9.-]+$ ]]; then
  echo "ARM_SUFFIX must look like _name (letters, digits, '.', '-')." >&2
  exit 2
fi
ARM="${ARM}${ARM_SUFFIX}"
ROOT="outputs/ampc/k_ladder_minimol_det"
GROUP="k-ladder-${SURROGATE_LABEL}"
if [[ "${SMOKE}" == "1" ]]; then
  ROOT="outputs/ampc/k_ladder_minimol_det_smoke"
  GROUP="k-ladder-minimol-det-smoke"
  ARM="${ARM}_smoke${SLURM_JOB_ID:-local}"
fi
OUTPUT_DIR="${ROOT}/${ARM}"

for required in "${CHECKPOINT}" "${EVAL_CSV}" "${PRIOR_DIR}/noise_fit.json" "${BASE_CONFIG}" \
  "scripts/k_ladder_params.py" "data/ampc_svgpscale_20000.csv"; do
  if [[ ! -e "${required}" ]]; then
    echo "Missing ${required}." >&2
    exit 2
  fi
done

# Some Mila nodes fail now and then to open a shared library at import. Try the arm's imports
# first, and start only once they succeed.
for attempt in 1 2 3 4 5; do
  if .venv/bin/python -c "import scipy.linalg, scipy.optimize, rdkit.Chem, pydantic, torch, graphium.features, minimol, transformers, activelearning.main" >/dev/null; then
    break
  fi
  echo "import check ${attempt} failed on $(hostname) at $(date -Is)" >&2
  if [[ "${attempt}" == "5" ]]; then exit 3; fi
  sleep 60
done

PARAMS="$(python3 scripts/k_ladder_params.py "${EVAL_CSV}" --k "${K}" --column score_pprop_mean_log)"
read -r BETA LOG_SCORE_FLOOR DIST_MEDIAN DIST_P99 DIST_P5 DIST_N <<< "${PARAMS}"
if [[ -z "${BETA:-}" || -z "${LOG_SCORE_FLOOR:-}" ]]; then
  echo "scripts/k_ladder_params.py printed nothing for K=${K} on ${EVAL_CSV}." >&2
  exit 2
fi
NOISE_STD="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['noise_std'])" "${PRIOR_DIR}/noise_fit.json")"

# The scores behind beta must be this checkpoint's, not an earlier retraining's.
CHECKPOINT_SHA="$(sha256sum "${CHECKPOINT}" | cut -d' ' -f1)"
PRIOR_SHA="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['checkpoint_sha256'])" "${PRIOR_DIR}/meta.json")"
if [[ "${CHECKPOINT_SHA}" != "${PRIOR_SHA}" ]]; then
  echo "${PRIOR_DIR} was scored with another checkpoint; rescore it." >&2
  exit 2
fi

RUN_NAME="${ARM//_/-}-${SLURM_JOB_ID:-local}"
TAGS="k-ladder,minimol,deterministic,greedy,${MODEL},no-docking,${TRANSFORM},K${K},beta${BETA},vargrad,floor${LOG_SCORE_FLOOR},floor-p5,steps${N_TRAIN_STEPS},restored-state,1-round,seed${SEED}${DESALT_TAG}${ARM_SUFFIX:+,suffix${ARM_SUFFIX}}"
ORACLE="oracle={type: ConstantOracle, value: 0.0, fidelity_costs: {1: 1.0}}"
BUDGET="budget={available_budget: 1.0, schedule: {type: constant, value: 1.0}, max_rounds: 1}"
LOGGER="logger={type: MultiLogger, loggers: [{type: ConsoleLogger, project_name: ${WANDB_PROJECT}, run_name: ${RUN_NAME}}, {type: WandbLogger, project_name: ${WANDB_PROJECT}, run_name: ${RUN_NAME}, entity: models-mila5723, group: ${GROUP}, tags: [mila,${TAGS}]}]}"

OVERRIDES=(
  "surrogate.state_path=${CHECKPOINT}"
  "surrogate.noise_std=${NOISE_STD}"
  "surrogate.pprop_samples_path=${OUTPUT_DIR}/pool_pprop_samples_round_{round}.npy"
  "sampler.reward_transform=${TRANSFORM}"
  "sampler.beta=${BETA}"
  "sampler.n_train_steps=${N_TRAIN_STEPS}"
  "sampler.n_samples=${N_SAMPLES}"
  "sampler.initial_log_z=0"
  "sampler.loss=${LOSS}"
  "sampler.log_score_floor=${LOG_SCORE_FLOOR}"
  "sampler.log_z_learning_rate=0.01"
  "sampler.max_generation_attempts=${MAX_GENERATION_ATTEMPTS}"
  "sampler.desalt_largest_fragment=${DESALT_BOOL}"
  "runtime.seed=${SEED}"
  "sampler.seed=${SEED}"
  "run_writer.output_dir=${OUTPUT_DIR}"
  "sampler.reject_log_path=${OUTPUT_DIR}/rejects_round_{round}.csv"
  "sampler.pool_log_path=${OUTPUT_DIR}/generated_pool_round_{round}.csv"
  "sampler.training_step_log_path=${OUTPUT_DIR}/training_steps_round_{round}.csv"
  "sampler.training_sample_log_path=${OUTPUT_DIR}/training_samples_round_{round}.csv.gz"
  "sampler.generation_summary_path=${OUTPUT_DIR}/generation_summary_round_{round}.json"
  "${ORACLE}"
  "${BUDGET}"
  "${LOGGER}"
  "${@:4}"
)

source .venv/bin/activate
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1

echo "arm        ${ARM}"
echo "surrogate  deterministic MiniMol ${MODEL} (config ${CONFIG_ID}), greedy"
echo "K          ${K}   beta ${BETA}   floor ${LOG_SCORE_FLOOR} (5th percentile)"
echo "dist       median ${DIST_MEDIAN}   p99 ${DIST_P99}   p5 ${DIST_P5}   n ${DIST_N}"
echo "steps      ${N_TRAIN_STEPS}   seed ${SEED} (runtime and sampler)   pool ${N_SAMPLES}"
echo "desalt     ${DESALT_BOOL}"
echo "output     ${OUTPUT_DIR}"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  python - "${BASE_CONFIG}" "${OVERRIDES[@]}" <<'PY'
import sys
from activelearning.config import ActiveLearningConfig
from activelearning.utils.config_loader import load_and_parse
cfg = load_and_parse(sys.argv[1], ActiveLearningConfig, overrides=sys.argv[2:])
print("-- config parsed --")
for name, value in (("surrogate", cfg.surrogate), ("acquisition", cfg.acquisition)):
    print(name, value)
print("sampler.seed", cfg.sampler.seed, " runtime.seed", cfg.runtime.seed, " beta", cfg.sampler.beta,
      " floor", cfg.sampler.log_score_floor, " desalt", cfg.sampler.desalt_largest_fragment)
PY
  echo "DRY_RUN=1: stopping before any output directory is created."
  exit 0
fi

if compgen -G "${OUTPUT_DIR}/generated_pool_round_*.csv" > /dev/null; then
  echo "${OUTPUT_DIR} already holds a generated pool from an earlier run; use ARM_SUFFIX." >&2
  exit 2
fi
export WANDB_DIR="${OUTPUT_DIR}"
mkdir -p "${WANDB_DIR}" slurm_logs

# The Slurm log is data (the marginal-acceptance figure parses it): keep a copy with the arm,
# whatever way the job ends.
keep_log() {
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    for ext in out err; do
      cp -f "slurm_logs/ampc_klm_det_${SLURM_JOB_ID}.${ext}" "${OUTPUT_DIR}/slurm_${SLURM_JOB_ID}.${ext}" 2>/dev/null || true
    done
  fi
}
trap keep_log EXIT

GIT_COMMIT="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
GIT_DIRTY="false"
if [[ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]]; then GIT_DIRTY="true"; fi
cat > "${OUTPUT_DIR}/arm_params.json" <<JSON
{
  "arm": "${ARM}",
  "surrogate": "${SURROGATE_LABEL}",
  "model": "${MODEL}",
  "config_id": "${CONFIG_ID}",
  "inference": "deterministic, one pass, dropout off",
  "score_cap": "peak of g",
  "noise_std": ${NOISE_STD},
  "checkpoint": "${CHECKPOINT}",
  "checkpoint_sha256": "${CHECKPOINT_SHA}",
  "desalt_largest_fragment": ${DESALT_BOOL},
  "K": ${K},
  "beta": ${BETA},
  "log_score_floor": ${LOG_SCORE_FLOOR},
  "floor_rule": "5th percentile of score_pprop_mean_log on gp_molformer_set",
  "dist_median": ${DIST_MEDIAN},
  "dist_p99": ${DIST_P99},
  "dist_p5": ${DIST_P5},
  "dist_n": ${DIST_N},
  "dist_csv": "${EVAL_CSV}",
  "seed": ${SEED},
  "sampler_seed": ${SEED},
  "n_train_steps": ${N_TRAIN_STEPS},
  "n_samples": ${N_SAMPLES},
  "max_generation_attempts": ${MAX_GENERATION_ATTEMPTS},
  "reward_transform": "${TRANSFORM}",
  "loss": "${LOSS}",
  "base_config": "${BASE_CONFIG}",
  "slurm_job_id": "${SLURM_JOB_ID:-none}",
  "git_commit": "${GIT_COMMIT}",
  "git_dirty": ${GIT_DIRTY}
}
JSON
python3 -c "import json,sys; json.load(open(sys.argv[1]))" "${OUTPUT_DIR}/arm_params.json"
# The code as run, since the tree may be uncommitted.
mkdir -p "${OUTPUT_DIR}/code"
cp src/activelearning/applications/molecules/mc_dropout_minimol.py \
  src/activelearning/acquisition/mc_pprop_ucb.py \
  jobs/k_ladder_minimol_det_mila.sh "${BASE_CONFIG}" "${OUTPUT_DIR}/code/" 2>/dev/null || true

export WANDB_NOTES="${DESALT_NOTE}K-LADDER arm ${ARM}, on Mila, WITHOUT DOCKING: one active-learning round training the S3-GFN policy against the greedy score g(min(pProp, peak of g)) of a frozen deterministic MiniMol surrogate (${MODEL}, config ${CONFIG_ID}, one pass, dropout off). log R = beta * log g with K=${K}, beta=${BETA}, floor ${LOG_SCORE_FLOOR}. ORACLE IS A STUB: ignore every y-derived number. Sampler seed and runtime seed are both ${SEED}."
printf '%s\n' "${WANDB_NOTES}" > "${OUTPUT_DIR}/arm_description.txt"

python "${ENTRY:-scripts/run_with_sigterm_flush.py}" "${BASE_CONFIG}" "${OVERRIDES[@]}"

# Similarity of the pool, within itself and to both training sets; the figures need these.
python scripts/pool_diversity.py "${OUTPUT_DIR}"
python scripts/pool_train_similarity.py "${OUTPUT_DIR}"
python scripts/pool_train_similarity.py --train-csv /home/mila/k/kreuzere/finetune_minimol/data/surrogate_v1/ampc_svgpscale_300000.csv --tag 300k "${OUTPUT_DIR}"
echo "arm finished $(date -Is)"
