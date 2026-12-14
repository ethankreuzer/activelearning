#!/bin/bash
# Four S3-GFN training variants on smart47 at K=1000 side by side, all with the "." token blocked and traced
# (scripts/s3gfn_trace.py). Each is jobs/k_ladder_minimol_det_mila.sh with its own arm suffix.
#   rtb     one learned log_z shared by the on-policy and the replay loss, instead of VarGrad's
#           separate one per batch
#   logz-8  rtb started about 2 nats below log E_prior[R] = -6.05, to see what a bad start costs
#   nodrop  policy trained without dropout and with fixed random features
#SBATCH --partition=short-unkillable
#SBATCH --gres=gpu:h100:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=3:00:00
#SBATCH --job-name=s3gfn_var_k1000
#SBATCH --output=slurm_logs/s3gfn_var_k1000_%j.out
set -uo pipefail
cd "${HOME}/activelearning"
export ENTRY=scripts/s3gfn_trace.py S3GFN_BLOCK_DOT=1
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES}"
mapfile -t CPUS < <(python3 -c "import os; print(*sorted(os.sched_getaffinity(0)), sep='\n')")
SHARE=$(( ${#CPUS[@]} / 4 )); JOB="${SLURM_JOB_ID}"; i=0; pids=()
trap 'echo "SIGTERM: waiting for the arms to flush"' TERM

run() {  # <K> <seed> <suffix> <no dropout: 0|1> [overrides...]
  local k="$1" seed="$2" suffix="$3" nodrop="$4"; shift 4
  local id="${JOB}_${i}" cpus; cpus="$(IFS=,; echo "${CPUS[*]:$(( i * SHARE )):${SHARE}}")"
  echo "K=${k} seed=${seed} ${suffix}  log slurm_logs/ampc_klm_det_${id}.out"
  SLURM_JOB_ID="${id}" CUDA_VISIBLE_DEVICES="${GPUS[$i]}" OMP_NUM_THREADS="${SHARE}" \
    SLURM_CPUS_PER_TASK="${SHARE}" ARM_SUFFIX="${suffix}" S3GFN_NO_DROPOUT="${nodrop}" \
    taskset -c "${cpus}" bash jobs/k_ladder_minimol_det_mila.sh smart47 "${k}" "${seed}" "$@" \
    > "slurm_logs/ampc_klm_det_${id}.out" 2> "slurm_logs/ampc_klm_det_${id}.err" &
  pids+=($!); i=$(( i + 1 ))
}

# log_z starts at each K's ideal value, estimated on the prior sample.
run 1000 42 _nodot-rtb 0 sampler.loss=rtb sampler.initial_log_z=-6.05
run 1000 43 _nodot-rtb 0 sampler.loss=rtb sampler.initial_log_z=-6.05
run 1000 42 _nodot-nodrop 1
run 1000 42 _nodot-rtb-logz-8 0 sampler.loss=rtb sampler.initial_log_z=-8

failed=0
for p in "${pids[@]}"; do
  while :; do wait "${p}"; status=$?; kill -0 "${p}" 2>/dev/null || break; done
  echo "pid ${p} exit ${status} $(date -Is)"; (( status == 0 )) || failed=1
done
exit "${failed}"
