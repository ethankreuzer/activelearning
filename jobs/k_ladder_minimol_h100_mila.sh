#!/bin/bash
# Four MiniMol UCB ladder arms (one per kappa) at one K, in ONE short-unkillable allocation:
# 4 H100s, one arm per card. short-unkillable requires 4 GPUs per job and allows 3 h.
#
#   sbatch jobs/k_ladder_minimol_h100_mila.sh            # K=1000, seed 42, desalted
#
# Each arm is exactly `DESALT=1 bash jobs/k_ladder_minimol_mila.sh <kappa> <K> <seed>`.
# Each writes its own log, copied into its arm folder as slurm_<jobid>.out (the
# marginal-acceptance figure parses it). A run killed at 3 h leaves no pool.
#SBATCH --partition=short-unkillable
#SBATCH --gres=gpu:h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=3:00:00
#SBATCH --job-name=klm_K1000
#SBATCH --output=slurm_logs/k_ladder_minimol_h100_%j.out
#SBATCH --error=slurm_logs/k_ladder_minimol_h100_%j.err

set -uo pipefail
cd "${HOME}/activelearning"
mkdir -p slurm_logs
nvidia-smi --query-gpu=index,name,memory.total --format=csv

KAPPAS="${KAPPAS:-0 5 10 50}"
K="${K:-1000}"
SEED="${SEED:-42}"
export DESALT=1
export OMP_NUM_THREADS=8

run_arm() {
  local kappa="$1" gpu="$2"
  local arm="kladder_minimol-ucb${kappa}-desalt_K${K}_s${SEED}_steps5000"
  local log="slurm_logs/ampc_k_ladder_minimol_${SLURM_JOB_ID}_ucb${kappa}.log"
  local status=0
  CUDA_VISIBLE_DEVICES="${gpu}" bash jobs/k_ladder_minimol_mila.sh "${kappa}" "${K}" "${SEED}" > "${log}" 2>&1 || status=$?
  cp -f "${log}" "outputs/ampc/k_ladder_minimol/${arm}/slurm_${SLURM_JOB_ID}.out" 2>/dev/null || true
  echo "kappa ${kappa} exit ${status}"
  return "${status}"
}

gpu=0
pids=()
for kappa in ${KAPPAS}; do
  echo "launch kappa=${kappa} K=${K} seed=${SEED} on GPU ${gpu}"
  run_arm "${kappa}" "${gpu}" &
  pids+=($!)
  gpu=$(( gpu + 1 ))
done

status=0
for pid in "${pids[@]}"; do wait "${pid}" || status=1; done
exit "${status}"
