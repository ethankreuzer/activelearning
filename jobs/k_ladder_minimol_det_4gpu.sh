#!/bin/bash
# Up to four arms of the deterministic MiniMol K ladder side by side, one per H100, on
# short-unkillable (3 h limit; its QOS takes only jobs of exactly 4 GPUs). Each arm is
# jobs/k_ladder_minimol_det_mila.sh unchanged, with its own GPU, CPU share and log.
#
#   sbatch jobs/k_ladder_minimol_det_4gpu.sh smart47:300:42 smart47:500:42 smart47:1000:42 smart47:300:43
#SBATCH --partition=short-unkillable
#SBATCH --gres=gpu:h100:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=3:00:00
#SBATCH --job-name=klm_det_4gpu
#SBATCH --output=slurm_logs/klm_det_4gpu_%j.out
set -uo pipefail
cd "${HOME}/activelearning"
if (( $# < 1 || $# > 4 )); then echo "usage: $0 <model:K:seed> (one to four)" >&2; exit 2; fi

IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES}"
if (( ${#GPUS[@]} < $# )); then echo "only ${#GPUS[@]} GPU(s) for $# arms" >&2; exit 2; fi
mapfile -t CPUS < <(python3 -c "import os; print(*sorted(os.sched_getaffinity(0)), sep='\n')")
SHARE=$(( ${#CPUS[@]} / 4 ))
JOB="${SLURM_JOB_ID}"

# At the time limit Slurm signals every process; the arms flush and exit, so keep waiting for them.
trap 'echo "SIGTERM: waiting for the arms to flush"' TERM

pids=(); i=0
for spec in "$@"; do
  IFS=':' read -r model k seed <<< "${spec}"
  cpus="$(IFS=,; echo "${CPUS[*]:$(( i * SHARE )):${SHARE}}")"
  # The arm names its log copy and W&B run after SLURM_JOB_ID, so each gets its own.
  id="${JOB}_${i}"
  echo "${spec}  gpu ${GPUS[$i]}  cpus ${cpus}  log slurm_logs/ampc_klm_det_${id}.out"
  SLURM_JOB_ID="${id}" CUDA_VISIBLE_DEVICES="${GPUS[$i]}" OMP_NUM_THREADS="${SHARE}" \
    SLURM_CPUS_PER_TASK="${SHARE}" taskset -c "${cpus}" \
    bash jobs/k_ladder_minimol_det_mila.sh "${model}" "${k}" "${seed}" \
    > "slurm_logs/ampc_klm_det_${id}.out" 2> "slurm_logs/ampc_klm_det_${id}.err" &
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
