#!/bin/bash
# Four pProp-scale MiniMol UCB arms in ONE short-unkillable allocation: 4 H100s, one arm per
# card. short-unkillable requires 4 GPUs per job and allows 3 h; the y-scale K=1000 job did
# four full arms in 1:20:42, so four arms fit with room.
#
# ARMS is a space-separated list of kappa:K:seed triples, at most four.
#
#   ARMS="0:30:42 0:100:42 0:300:42 0:1000:42" sbatch jobs/k_ladder_minimol_pprop_h100_mila.sh
#   ARMS="2:100:42 2:300:42 0:100:43 0:300:43" sbatch jobs/k_ladder_minimol_pprop_h100_mila.sh
#
# Each arm is exactly `DESALT=1 bash jobs/k_ladder_minimol_pprop_mila.sh <kappa> <K> <seed>`,
# and its log is copied into its arm folder as slurm_<jobid>.out, which the
# marginal-acceptance figure parses. An arm killed at the 3 h wall leaves no pool.
#SBATCH --partition=short-unkillable
#SBATCH --gres=gpu:h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=3:00:00
#SBATCH --job-name=klm_pprop
#SBATCH --output=slurm_logs/klm_pprop_h100_%j.out
#SBATCH --error=slurm_logs/klm_pprop_h100_%j.err

set -uo pipefail
cd "${HOME}/activelearning"
LOG_DIR="${LOG_DIR:-slurm_logs}"
mkdir -p slurm_logs "${LOG_DIR}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

ARMS="${ARMS:-0:30:42 0:100:42 0:300:42 0:1000:42}"
read -r -a ARM_LIST <<< "${ARMS}"
if (( ${#ARM_LIST[@]} < 1 || ${#ARM_LIST[@]} > 4 )); then
  echo "ARMS must hold one to four kappa:K:seed triples; got '${ARMS}'." >&2
  exit 2
fi
for spec in "${ARM_LIST[@]}"; do
  if [[ ! "${spec}" =~ ^(0|2):[0-9]+:[0-9]+$ ]]; then
    echo "Bad arm spec '${spec}'; expected kappa:K:seed with kappa 0 or 2." >&2
    exit 2
  fi
done

export DESALT=1
export OMP_NUM_THREADS=8

run_arm() {
  local kappa="$1" k="$2" seed="$3" gpu="$4"
  local arm="kladder_minimol-pprop-ucb${kappa}-desalt_K${k}_s${seed}_steps5000"
  local log="${LOG_DIR}/klm_pprop_${SLURM_JOB_ID}_ucb${kappa}_K${k}_s${seed}.log"
  local status=0
  CUDA_VISIBLE_DEVICES="${gpu}" bash jobs/k_ladder_minimol_pprop_mila.sh \
    "${kappa}" "${k}" "${seed}" > "${log}" 2>&1 || status=$?
  cp -f "${log}" "outputs/ampc/k_ladder_minimol_pprop/${arm}/slurm_${SLURM_JOB_ID}.out" \
    2>/dev/null || true
  echo "kappa ${kappa} K ${k} seed ${seed}: exit ${status}"
  return "${status}"
}

gpu=0
pids=()
for spec in "${ARM_LIST[@]}"; do
  IFS=: read -r kappa k seed <<< "${spec}"
  echo "launch kappa=${kappa} K=${k} seed=${seed} on GPU ${gpu}"
  run_arm "${kappa}" "${k}" "${seed}" "${gpu}" &
  pids+=($!)
  gpu=$(( gpu + 1 ))
done

status=0
for pid in "${pids[@]}"; do wait "${pid}" || status=1; done
exit "${status}"
