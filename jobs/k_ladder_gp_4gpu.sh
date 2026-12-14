#!/bin/bash
# Up to four arms of the GP K ladder side by side, one per H100, on short-unkillable (3 h limit;
# its QOS takes only jobs of exactly 4 GPUs). Each arm is jobs/k_ladder_mila.sh with "." blocked
# (BLOCK_DOT=1), its own GPU, CPU share and log. An arm is <surrogate>:<K>:<seed>:<loss>, where
# the loss is rtb or vargrad; the arm is named ..._nodot-rtb or ..._nodot, and under rtb its log_z
# starts 2 nats below the prior set's estimate (see jobs/k_ladder_mila.sh).
#
#   sbatch jobs/k_ladder_gp_4gpu.sh exactgp:250:42:rtb exactgp:250:42:vargrad exactgp:1000:42:rtb exactgp:1000:42:vargrad
#   DRY_RUN=1 bash jobs/k_ladder_gp_4gpu.sh exactgp:250:42:rtb elbo:1000:42:vargrad   # resolve each arm, run nothing
#
# The earlier arms of these surrogates ran on A100s, healthy ones in 1.3 to 2.0 h and an arm
# that hit the 500,000-attempt cap (ExactGP, K = 1000) in 1.75 to 2.0 h, so 3 h holds four of them
# with about an hour to spare.
#SBATCH --partition=short-unkillable
#SBATCH --gres=gpu:h100:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=3:00:00
#SBATCH --job-name=klg_4gpu
#SBATCH --output=slurm_logs/klg_4gpu_%j.out
set -uo pipefail
cd "${HOME}/activelearning"
if (( $# < 1 || $# > 4 )); then
  echo "usage: $0 <surrogate:K:seed:loss> (one to four; loss is rtb or vargrad)" >&2; exit 2
fi

# The arm's own environment: the loss and its name, with "." blocked in every one.
arm_env() {
  local loss="$1"
  case "${loss}" in
    rtb) echo "LOSS=rtb BLOCK_DOT=1 ARM_SUFFIX=_nodot-rtb" ;;
    vargrad) echo "LOSS=vargrad BLOCK_DOT=1 ARM_SUFFIX=_nodot" ;;
    *) echo "the loss of an arm must be rtb or vargrad, got '${loss}'" >&2; return 1 ;;
  esac
}
for spec in "$@"; do
  IFS=':' read -r surrogate k seed loss extra <<< "${spec}"
  if [[ -z "${loss:-}" || -n "${extra:-}" ]]; then
    echo "'${spec}' is not <surrogate:K:seed:loss>" >&2; exit 2
  fi
  arm_env "${loss}" > /dev/null || exit 2
done

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  failed=0
  for spec in "$@"; do
    IFS=':' read -r surrogate k seed loss <<< "${spec}"
    echo "################ ${spec}"
    # shellcheck disable=SC2046
    env $(arm_env "${loss}") DRY_RUN=1 bash jobs/k_ladder_mila.sh "${surrogate}" "${k}" "${seed}" 2>&1 \
      | grep -E '^(arm|loss|K |output)|sampler\.(loss|initial_log_z|block_fragment_separator)|Error|Missing' \
      || failed=1
  done
  exit "${failed}"
fi

IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES}"
if (( ${#GPUS[@]} < $# )); then echo "only ${#GPUS[@]} GPU(s) for $# arms" >&2; exit 2; fi
mapfile -t CPUS < <(python3 -c "import os; print(*sorted(os.sched_getaffinity(0)), sep='\n')")
SHARE=$(( ${#CPUS[@]} / 4 ))
if (( SHARE < 1 )); then echo "need at least 4 CPUs, have ${#CPUS[@]}" >&2; exit 2; fi
JOB="${SLURM_JOB_ID}"

# At the time limit Slurm signals every process; the arms flush and exit, so keep waiting for them.
trap 'echo "SIGTERM: waiting for the arms to flush"' TERM

pids=(); i=0
for spec in "$@"; do
  IFS=':' read -r surrogate k seed loss <<< "${spec}"
  cpus="$(IFS=,; echo "${CPUS[*]:$(( i * SHARE )):${SHARE}}")"
  # The arm names its log copy and W&B run after SLURM_JOB_ID, so each gets its own.
  id="${JOB}_${i}"
  echo "${spec}  gpu ${GPUS[$i]}  cpus ${cpus}  log slurm_logs/ampc_klg_${id}.out"
  # shellcheck disable=SC2046
  env $(arm_env "${loss}") SLURM_JOB_ID="${id}" CUDA_VISIBLE_DEVICES="${GPUS[$i]}" \
    OMP_NUM_THREADS="${SHARE}" SLURM_CPUS_PER_TASK="${SHARE}" taskset -c "${cpus}" \
    bash jobs/k_ladder_mila.sh "${surrogate}" "${k}" "${seed}" \
    > "slurm_logs/ampc_klg_${id}.out" 2> "slurm_logs/ampc_klg_${id}.err" &
  pids+=($!); i=$(( i + 1 ))
done

failed=0; i=0
for spec in "$@"; do
  while :; do
    wait "${pids[$i]}"; status=$?
    kill -0 "${pids[$i]}" 2>/dev/null || break  # a signal can end the wait before the arm ends
  done
  echo "${spec}  exit ${status}  $(date -Is)"
  (( status == 0 )) || failed=1
  i=$(( i + 1 ))
done
exit "${failed}"
