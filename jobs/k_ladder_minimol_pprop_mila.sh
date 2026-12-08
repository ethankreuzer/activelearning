#!/bin/bash
# One arm of the pProp-scale K ladder: MC-dropout MiniMol, UCB formed on pProp (section 7 of
# MINIMOL_UCB_KLADDER_PLAN.md), without docking.
# The MiniMol counterpart of jobs/k_ladder_mila.sh; plan: MINIMOL_UCB_KLADDER_PLAN.md.
#
#   sbatch jobs/k_ladder_minimol_pprop_mila.sh <kappa> <K> <seed> [extra overrides...]
#   DRY_RUN=1 bash jobs/k_ladder_minimol_pprop_mila.sh 2 100 42
#   SMOKE=1 sbatch jobs/k_ladder_minimol_pprop_mila.sh 2 100 42    # 100 steps, 2,000-molecule pool
#   DESALT=1 sbatch jobs/k_ladder_minimol_pprop_mila.sh 2 100 42   # keep the largest fragment
#
# DESALT=1 turns on sampler.desalt_largest_fragment, as in jobs/k_ladder_mila.sh. Such an arm is
# named kladder_minimol-ucb<k>-desalt_..., tagged "desalt", in W&B group ...-desalt.
#
# Needs scripts/minimol_pprop_ucb_prior.py to have run: beta and the floor come from
# outputs/ampc/k_ladder_minimol_pprop/prior/kappa<k>/eval/gp_molformer_set.csv, K = R(p99)/R(median)
# of log UCB, floor = its 5th percentile.
#SBATCH --partition=main
#SBATCH --gres=gpu:a100l:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --job-name=ampc_klm_pprop
#SBATCH --output=slurm_logs/ampc_klm_pprop_%j.out
#SBATCH --error=slurm_logs/ampc_klm_pprop_%j.err

set -euo pipefail

USAGE="usage: sbatch jobs/k_ladder_minimol_pprop_mila.sh <0|2> <K> <seed> [extra Hydra-style overrides...]"
KAPPA="${1:-}"
K="${2:-}"
SEED="${3:-}"
if [[ ! "${KAPPA}" =~ ^(0|2)$ || ! "${K}" =~ ^[0-9]*\.?[0-9]+$ || ! "${SEED}" =~ ^[0-9]+$ ]]; then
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

BASE_CONFIG="config/ampc/reward_shape_minimol_ucb.yaml"
PRIOR_DIR="outputs/ampc/k_ladder_minimol_pprop/prior"
EVAL_CSV="${PRIOR_DIR}/kappa${KAPPA}/eval/gp_molformer_set.csv"
CHECKPOINT="/home/mila/k/kreuzere/finetune_minimol/outputs/surrogate_pprop_v1/stage2_v1/e7b59f31/seed0/final.pt"
DESALT="${DESALT:-0}"
if [[ ! "${DESALT}" =~ ^[01]$ ]]; then
  echo "DESALT must be 0 or 1, got '${DESALT}'." >&2
  exit 2
fi
SURROGATE_LABEL="minimol-pprop-ucb${KAPPA}"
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
ROOT="outputs/ampc/k_ladder_minimol_pprop"
GROUP="k-ladder-minimol-pprop-ucb${KAPPA}${DESALT_SUFFIX}"
if [[ "${SMOKE}" == "1" ]]; then
  ROOT="outputs/ampc/k_ladder_minimol_pprop_smoke"
  GROUP="k-ladder-minimol-smoke"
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

PARAMS="$(python3 scripts/k_ladder_params.py "${EVAL_CSV}" --k "${K}" --column score_pprop_ucb_log)"
read -r BETA LOG_SCORE_FLOOR DIST_MEDIAN DIST_P99 DIST_P5 DIST_N <<< "${PARAMS}"
if [[ -z "${BETA:-}" || -z "${LOG_SCORE_FLOOR:-}" ]]; then
  echo "scripts/k_ladder_params.py printed nothing for K=${K} on ${EVAL_CSV}." >&2
  exit 2
fi
NOISE_STD="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['noise_std'])" "${PRIOR_DIR}/noise_fit.json")"

RUN_NAME="${ARM//_/-}-${SLURM_JOB_ID:-local}"
TAGS="k-ladder,minimol,mc-dropout,ucb,kappa${KAPPA},no-docking,${TRANSFORM},K${K},beta${BETA},vargrad,floor${LOG_SCORE_FLOOR},floor-p5,steps${N_TRAIN_STEPS},restored-state,1-round,seed${SEED}${DESALT_TAG}${ARM_SUFFIX:+,suffix${ARM_SUFFIX}}"
ORACLE="oracle={type: ConstantOracle, value: 0.0, fidelity_costs: {1: 1.0}}"
BUDGET="budget={available_budget: 1.0, schedule: {type: constant, value: 1.0}, max_rounds: 1}"
LOGGER="logger={type: MultiLogger, loggers: [{type: ConsoleLogger, project_name: ${WANDB_PROJECT}, run_name: ${RUN_NAME}}, {type: WandbLogger, project_name: ${WANDB_PROJECT}, run_name: ${RUN_NAME}, entity: models-mila5723, group: ${GROUP}, tags: [mila,${TAGS}]}]}"

OVERRIDES=(
  "acquisition={type: MCDropoutPPropUCB, kappa: ${KAPPA}}"
  "surrogate.state_path=${CHECKPOINT}"
  "surrogate.noise_std=${NOISE_STD}"
  "surrogate.pool_samples_path=${OUTPUT_DIR}/pool_samples_round_{round}.npy"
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
echo "surrogate  MC-dropout MiniMol, UCB kappa ${KAPPA}"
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
      cp -f "slurm_logs/ampc_klm_pprop_${SLURM_JOB_ID}.${ext}" "${OUTPUT_DIR}/slurm_${SLURM_JOB_ID}.${ext}" 2>/dev/null || true
    done
  fi
}
trap keep_log EXIT

GIT_COMMIT="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
GIT_DIRTY="false"
if [[ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]]; then GIT_DIRTY="true"; fi
CHECKPOINT_SHA="$(sha256sum "${CHECKPOINT}" | cut -d' ' -f1)"
cat > "${OUTPUT_DIR}/arm_params.json" <<JSON
{
  "arm": "${ARM}",
  "surrogate": "${SURROGATE_LABEL}",
  "kappa": ${KAPPA},
  "score_cap": "peak of g",
  "train_passes": 50,
  "pool_passes": 100,
  "noise_std": ${NOISE_STD},
  "checkpoint": "${CHECKPOINT}",
  "checkpoint_sha256": "${CHECKPOINT_SHA}",
  "desalt_largest_fragment": ${DESALT_BOOL},
  "K": ${K},
  "beta": ${BETA},
  "log_score_floor": ${LOG_SCORE_FLOOR},
  "floor_rule": "5th percentile of score_ucb_log on gp_molformer_set",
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
  jobs/k_ladder_minimol_pprop_mila.sh "${BASE_CONFIG}" "${OUTPUT_DIR}/code/" 2>/dev/null || true

export WANDB_NOTES="${DESALT_NOTE}K-LADDER arm ${ARM}, on Mila, WITHOUT DOCKING: one active-learning round training the S3-GFN policy against UCB formed ON THE pProp SCALE, g(min(mean_pProp + ${KAPPA} * SD_pProp, peak of g)) with the hit-rate model applied ONCE, of a frozen MC-dropout MiniMol surrogate, T=50 for the reward and T=100 for the final pool. log R = beta * log UCB with K=${K}, beta=${BETA}, floor ${LOG_SCORE_FLOOR}. ORACLE IS A STUB: ignore every y-derived number. Sampler seed and runtime seed are both ${SEED}. Kappa is NOT comparable with a y-scale arm's. Plan: MINIMOL_UCB_KLADDER_PLAN.md section 7."
printf '%s\n' "${WANDB_NOTES}" > "${OUTPUT_DIR}/arm_description.txt"

python scripts/run_with_sigterm_flush.py "${BASE_CONFIG}" "${OVERRIDES[@]}"

# Similarity of the pool, within itself and to both training sets; the figures need these.
python scripts/pool_diversity.py "${OUTPUT_DIR}"
python scripts/pool_train_similarity.py "${OUTPUT_DIR}"
python scripts/pool_train_similarity.py --train-csv /home/mila/k/kreuzere/finetune_minimol/data/surrogate_v1/ampc_svgpscale_300000.csv --tag 300k "${OUTPUT_DIR}"
echo "arm finished $(date -Is)"
