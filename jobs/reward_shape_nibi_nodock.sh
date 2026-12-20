#!/bin/bash
# Nibi reward-shape arm WITHOUT DOCKING: train the S3-GFN policy, generate the
# pool, rank it, and close the round on a stubbed oracle.
#
#   LOG_SCORE_FLOOR=-250 sbatch jobs/reward_shape_nibi_nodock.sh power 0.03 1000 5000
#
# This is jobs/reward_shape_mila.sh's experiment on jobs/reward_shape_nibi.sh's
# hardware. It exists because the four Mila arms of 2026-10-28 all stayed flat
# -- prior_divergence ~0 and reward/raw_mean pinned exactly at each arm's own
# floor -- while all three Nibi arms of 2026-10-27 learned, on byte-identical
# configs. The split is perfectly confounded with cluster and is not yet
# explained, so reward-shape arms run here until it is.
#
# WHAT IS NOT MEASURED HERE. The oracle is ConstantOracle: every molecule gets
# the same made-up label, the budget is 1, and one "query" closes the round.
# IGNORE dataset/general/docked/*, surrogate/general/held_out/* and every other
# y-derived number. The answer is entirely in the sampler diagnostics, which are
# collected before the oracle is reached. Dock the winning arm with
# jobs/reward_shape_nibi.sh.
#
# One H100. Docking is what made jobs/reward_shape_nibi.sh ask for 14 cores and
# 250G (num_workers sizes the Dock3 pool from the job's CPUs); with the oracle
# stubbed, resolve_num_workers is never read and nothing in this path uses CPU
# parallelism, so 4 cores and 32G serve host-side torch and the selection pass's
# dataframes. The GPU still bills as one GPU either way, but a smaller request
# fits more backfill windows.
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
# Measured on the three docked Nibi arms of 2026-10-27, per stage: training
# 61-66 min at 5,000 steps, generation 8 min (beta 0.03) to 25 min (beta 0.015,
# which needed 707,584 attempts), selection 3.3 min, surrogate restore and
# acquisition update under a minute. So ~80-100 min typical; 3 h leaves margin
# for a generation pass that struggles without asking for the 8 h a docked arm
# needs.
#SBATCH --time=3:00:00
#SBATCH --job-name=ampc_reward_shape_nibi_nodock
# Re-check before every submit: `sshare -U -u $USER`. On 2026-10-28
# def-yvesbrun_gpu sat at EffectvUsage 1.000 and FairShare 0.155, which put a
# 40-minute job three days out, so override on the command line when another
# allocation is appropriate:
#   sbatch --account=<other>_gpu jobs/reward_shape_nibi_nodock.sh ...
#SBATCH --account=def-yvesbrun_gpu
#SBATCH --output=slurm_logs/ampc_reward_shape_nibi_nodock_%j.out
#SBATCH --error=slurm_logs/ampc_reward_shape_nibi_nodock_%j.err

set -euo pipefail

TRANSFORM="${1:-}"
BETA="${2:-}"
INITIAL_LOG_Z="${3:-}"
N_TRAIN_STEPS="${4:-}"
SEED="${5:-}"
if [[ ! "${TRANSFORM}" =~ ^(exponential|power)$ \
      || ! "${BETA}" =~ ^[0-9]*\.?[0-9]+$ \
      || ! "${INITIAL_LOG_Z}" =~ ^-?[0-9]*\.?[0-9]+$ \
      || ! "${N_TRAIN_STEPS}" =~ ^[0-9]+$ \
      || "${N_TRAIN_STEPS}" -lt 100 \
      || ! "${SEED}" =~ ^[0-9]*$ ]]; then
  echo "usage: sbatch jobs/reward_shape_nibi_nodock.sh <exponential|power> <beta> <initial_log_z> <n_train_steps> [seed]" >&2
  echo "n_train_steps is an integer of at least 100; the seed is optional." >&2
  exit 2
fi

# Fixed for the whole study. INITIAL_LOG_Z and LOG_Z_LR are unused under vargrad
# and kept only so switching back to rtb needs no edit here.
LOG_SCORE_FLOOR="${LOG_SCORE_FLOOR:--500}"
if [[ ! "${LOG_SCORE_FLOOR}" =~ ^-[0-9]+(\.[0-9]+)?$ ]]; then
  echo "LOG_SCORE_FLOOR must be a negative number, e.g. -250." >&2
  exit 2
fi
LOSS="vargrad"
LOG_Z_LR="0.01"

# Only svgp300k: this script exists for the Mila/Nibi comparison, and that is
# the surrogate both sides ran.
BASE_CONFIG="config/ampc/reward_shape_svgp300k.yaml"
FITTED_DIR="outputs/ampc/variational_gp/svgpscale_300000_svgp_M1024_iso_matern_scaled_pm0.03956_elbo_cosine_lr3e-3_steps10064_fp32"
SURROGATE_TAGS="svgp,M1024,elbo,svgpscale-300k,lr3e-3,steps10064,pinned-mean,fp32"
WANDB_PROJECT="ampc-reward-shape-svgp"

ARM="reward_${TRANSFORM}_beta${BETA}_vargrad_floor${LOG_SCORE_FLOOR}_steps${N_TRAIN_STEPS}"
SEED_OVERRIDE=()
SEED_TAG=""
if [[ -n "${SEED}" ]]; then
  ARM="${ARM}_s${SEED}"
  SEED_OVERRIDE=("runtime.seed=${SEED}")
  SEED_TAG=",seed${SEED}"
fi
ARM="${ARM}_svgp300k_m1024_fp32"
# Optional suffix for rerunning an arm whose settings are unchanged, so the
# rerun gets its own directory instead of colliding with the earlier pool.
ARM_SUFFIX="${ARM_SUFFIX:-}"
if [[ -n "${ARM_SUFFIX}" && ! "${ARM_SUFFIX}" =~ ^_[A-Za-z0-9.-]+$ ]]; then
  echo "ARM_SUFFIX must look like _name (letters, digits, '.', '-')." >&2
  exit 2
fi
ARM="${ARM}${ARM_SUFFIX}"

cd "${HOME}/activelearning"
source .venv/bin/activate

export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1   # nothing is downloaded: the prior and encoder are cached
# Nibi compute nodes have no internet, so wandb buffers to disk and is synced
# from a login node afterwards. The command is printed at the end.
export WANDB_MODE=offline

STATE_PATH="${FITTED_DIR}/surrogate_state.pt"
# A separate root from reward_shape_nibi/, so a stubbed arm is never mistaken
# for a docked one when reading results off disk.
OUTPUT_DIR="outputs/ampc/reward_shape_nibi_nodock/${ARM}"
REJECT_LOG_PATH="${OUTPUT_DIR}/rejects_round_{round}.csv"
POOL_LOG_PATH="${OUTPUT_DIR}/generated_pool_round_{round}.csv"

for required in \
  "${STATE_PATH}" \
  "data/ampc_svgpscale_300000.csv" \
  "cache/ampc/exact_dkl_top_n/svgpscale_300000.npy" \
  "minimol_ampc_encoder/model/final.pt"; do
  if [[ ! -e "${required}" ]]; then
    echo "Missing ${required}." >&2
    echo "This arm restores a surrogate rather than fitting one, so the fitted" >&2
    echo "state, its training set, its feature cache and the MiniMol encoder" >&2
    echo "must all be present." >&2
    exit 2
  fi
done
# Never overwrite an earlier run's generated pool: it is the arm's result.
if compgen -G "${OUTPUT_DIR}/generated_pool_round_*.csv" > /dev/null; then
  echo "${OUTPUT_DIR} already holds a generated pool from an earlier run." >&2
  echo "Rerun with a suffix, e.g. ARM_SUFFIX=_rerun2 sbatch jobs/reward_shape_nibi_nodock.sh $*" >&2
  exit 2
fi

# Per-arm, so concurrent arms never race on a shared ./wandb/latest-run symlink.
export WANDB_DIR="${OUTPUT_DIR}"
mkdir -p "${WANDB_DIR}" slurm_logs

export WANDB_NOTES="REWARD-SHAPE TUNING arm ${ARM}, on NIBI, WITHOUT DOCKING. One active-learning round training the S3-GFN policy against a fixed GIBBON acquisition on a frozen surrogate, then one stubbed oracle query.
THE QUESTION THIS RUN ASKS: at this (beta, floor, step count), does the policy keep finding higher-acquisition molecules without losing validity (the floor's failure mode) or collapsing onto a few modes (beta's failure mode)? The answer is entirely in the per-step sampler figures; nothing downstream of the oracle is meaningful.
WHY ON NIBI AND NOT MILA. jobs/reward_shape_mila.sh asks the same question more cheaply, but all four Mila arms of 2026-10-28 failed to learn -- above_floor_fraction median 0, |prior_divergence| < 0.32, and reward/raw_mean sitting EXACTLY at each arm's own floor (-499.1, -499.8, -250.0, -150.0) -- while all three Nibi arms of 2026-10-27 learned (prior_divergence 4.87 to 16.5, raw_mean -408 against a -500 floor). One Mila arm was a direct replication of the Nibi winner at the same beta, floor and step count and reached prior_divergence -0.20 against Nibi's 4.87. Configs are byte-identical and the dataset file is the same 300,000 rows on both. The split is perfectly confounded with cluster and is NOT explained; until it is, arms that must be trusted run here.
ORACLE IS A STUB. oracle=ConstantOracle returns the same label for every molecule, and the budget is 1, so one molecule is 'labelled' at a made-up value and the round closes. The real Dock3Oracle is available on this cluster but is deliberately not used: docking is ~3.5 h of the 6.6 h a full arm costs and answers nothing this scan asks. IGNORE dataset/general/docked/*, surrogate/general/held_out/* and every other y-derived number in this run: they describe the stub, not chemistry. Dock the winning arm with jobs/reward_shape_nibi.sh.
Surrogate: RESTORED, NOT REFITTED. The sparse variational GP is rebuilt on the 300,000-molecule nested scaling set data/ampc_svgpscale_300000.csv and its fitted parameters -- 1024 inducing points and their variational distribution, kernel, noise, input scaling and output standardization -- are loaded from ${STATE_PATH} in place of training. See ${FITTED_DIR}/arm_description.txt for how that fit was obtained. It is far more confident than the exact GPs, so log GIBBON runs much lower (gp_molformer_set median -2,688, 99th percentile -1,146): the floor of ${LOG_SCORE_FLOOR} is set for that range rather than the exact GPs'.
Acquisition: GIBBON (QLowerBoundMaxValueEntropy), log_space=true so the information gain never underflows, log_output=false so it is returned on the VALUE scale, which is what the reward transform needs. Max-value support is capped at 100,000 of the 300,000 training molecules by the deterministic fidelity/target-stratified reservoir, as in the scaling study.
Reward: transform=${TRANSFORM}, beta=${BETA}, log(acq) floored at the FIXED value ${LOG_SCORE_FLOOR} nats, the same for every batch, so a molecule's reward depends on that molecule alone and everything below the floor is tied. About 77% of a trained pool has acq exactly 0.0 -- GIBBON underflowed, so it is at -inf and tied at any floor -- and the band between -500 and -150 is nearly empty: the fraction of the beta=0.03/-500 pool clearing each floor was 0.2280 at -500, 0.2137 at -250, 0.1776 at -150. Raising the floor therefore barely changes WHICH molecules are graded and mostly shrinks the gap between the tied mass and the tail. Loss: VARGRAD, so there is no log_z parameter and an offset shared by the whole batch contributes no gradient; INITIAL_LOG_Z (${INITIAL_LOG_Z}) and LOG_Z_LR (${LOG_Z_LR}) are passed but UNUSED.
WHAT THE THREE DOCKED NIBI ARMS OF 2026-10-27 ESTABLISHED, which this scan follows up: floor depth governs VALIDITY and beta governs DIVERSITY, and they fail in different directions. Both floor -500 arms held validity >= 0.83; the single floor -1000 arm fell to 0.545 with 47.5% of its rejects disconnected, because a deep floor pays out for being slightly unusual rather than genuinely good and the cheapest route to unusual in SMILES space is syntactic. Separately, beta=0.1 at floor -500 kept validity 0.882 and the largest prior_divergence of any arm (16.5) but rejected 90.1% of its generations as duplicates, burned 2,000,000 attempts without assembling a 100,000-molecule pool, and terminated partial.
WHAT TO READ: train/batch_health for BOTH validity and uniqueness, read AT the step acq/trajectory plateaus rather than as a run-level average (in the beta=0.03 arm validity was 0.92 at the plateau and 0.70 at the end, and its average of 0.83 describes neither); the step at which reward/above_floor_fraction first leaves zero, which is how long the policy searched before the reward said anything (~1,150 steps at floor -500, ~700 at floor -1000) and is what bounds how shallow the floor can go; the step at which acq/trajectory plateaus, after which further steps cost validity and buy nothing; reward/effective_support and reward/concentration; train/prior_divergence, which on this evidence does NOT predict validity loss; and the training-loss panel. A falling online RTB is not automatically good: in the floor -1000 arm it peaked at step 1,200 and fell because the policy had converged onto an off-manifold mode, over exactly the window in which validity collapsed.
TRAINING LENGTH: this arm runs ${N_TRAIN_STEPS} steps. A shorter arm is not a longer one stopped early -- the warmup/decay schedule spans n_train_steps, so 2,500 steps decays the learning rate twice as fast as 5,000.
Arm name: ${ARM}. Submitted with: sbatch jobs/reward_shape_nibi_nodock.sh $*   (Slurm job ${SLURM_JOB_ID:-unknown})"
printf '%s\n' "${WANDB_NOTES}" > "${OUTPUT_DIR}/arm_description.txt"

RUN_NAME="${ARM//_/-}-${SLURM_JOB_ID:-local}"
TAGS="reward-shape,no-docking,${TRANSFORM},beta${BETA},vargrad,floor${LOG_SCORE_FLOOR},steps${N_TRAIN_STEPS},${SURROGATE_TAGS},restored-state,1-round${SEED_TAG}${ARM_SUFFIX:+,suffix${ARM_SUFFIX}}"

# Restated as one YAML value each rather than overridden field by field:
# OmegaConf.from_dotlist reads every path segment as a dict key, so
# `oracle.type=...` would merge onto the config's Dock3Oracle mapping and leave
# its receptor paths behind, and `logger.loggers.0.run_name=...` would build a
# dict under `loggers` and die with "Cannot merge DictConfig with ListConfig".
# config/ampc/overrides/nibi_single_fidelity.yaml is deliberately NOT passed:
# all it does is point the Dock3Oracle at the receptors and dock64, and the
# oracle is replaced wholesale below.
ORACLE="oracle={type: ConstantOracle, value: 0.0, fidelity_costs: {1: 1.0}}"
# One stubbed query, so the round closes without pretending to label a pool.
# The selector still ranks the whole 100k pool by acquisition, which is the
# path worth exercising; it just keeps one molecule.
BUDGET="budget={available_budget: 1.0, schedule: {type: constant, value: 1.0}, max_rounds: 1}"
LOGGER="logger={type: MultiLogger, loggers: [{type: ConsoleLogger, project_name: ${WANDB_PROJECT}, run_name: ${RUN_NAME}}, {type: WandbLogger, project_name: ${WANDB_PROJECT}, run_name: ${RUN_NAME}, entity: models-mila5723, group: reward-shape-tuning, tags: [nibi,${TAGS}]}]}"

# scripts/run_with_sigterm_flush.py wraps activelearning.main so the SIGTERM
# Slurm sends at the wall clock becomes a clean shutdown, flushing buffered
# wandb and run-writer output instead of losing the round.
# --no-sync keeps uv from re-resolving dependencies over a network this node
# does not have.
# "${@:6}" and not "${@:5}": argument 5 is the seed, which is consumed above.
uv run --no-sync python scripts/run_with_sigterm_flush.py \
  "${BASE_CONFIG}" \
  "sampler.reward_transform=${TRANSFORM}" \
  "sampler.beta=${BETA}" \
  "sampler.n_train_steps=${N_TRAIN_STEPS}" \
  "sampler.initial_log_z=${INITIAL_LOG_Z}" \
  "sampler.loss=${LOSS}" \
  "sampler.log_score_floor=${LOG_SCORE_FLOOR}" \
  "sampler.log_z_learning_rate=${LOG_Z_LR}" \
  "${SEED_OVERRIDE[@]}" \
  "run_writer.output_dir=${OUTPUT_DIR}" \
  "sampler.reject_log_path=${REJECT_LOG_PATH}" \
  "sampler.pool_log_path=${POOL_LOG_PATH}" \
  "${ORACLE}" \
  "${BUDGET}" \
  "${LOGGER}" \
  "${@:6}"

echo
echo "Done. Sync from a login node with:"
echo "  wandb sync ${OUTPUT_DIR}/wandb/offline-run-*"
