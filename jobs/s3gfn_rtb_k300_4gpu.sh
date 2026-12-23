#!/bin/bash
# The missing rungs of the RTB / "." blocked ladder on smart47, side by side, each traced
# (scripts/s3gfn_trace.py). Same recipe as jobs/s3gfn_variants_4gpu.sh: every arm is
# jobs/k_ladder_minimol_det_mila.sh with ARM_SUFFIX=_nodot-rtb, loss rtb and policy dropout on.
# Written 2026-12-15, because the RTB arms stopped at K = 500 (seed 42) and K = 1000 (seeds
# 42, 43): K = 300, the rung the GP ladder chose, had never been run under RTB, and K = 500
# had only one seed. The fourth GPU is idle; short-unkillable's QOS takes only 4-GPU jobs.
#SBATCH --partition=short-unkillable
#SBATCH --gres=gpu:h100:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=3:00:00
#SBATCH --job-name=s3gfn_rtb_k300
#SBATCH --output=slurm_logs/s3gfn_rtb_k300_%j.out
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

# log_z starts at each K's ideal value on the prior sample: log E_prior[exp(beta * max(r, floor))],
# the same estimate that gave -5.71 at K=500 and -6.05 at K=1000.
run 300 42 _nodot-rtb 0 sampler.loss=rtb sampler.initial_log_z=-5.43
run 300 43 _nodot-rtb 0 sampler.loss=rtb sampler.initial_log_z=-5.43
run 500 43 _nodot-rtb 0 sampler.loss=rtb sampler.initial_log_z=-5.71

failed=0
for p in "${pids[@]}"; do
  while :; do wait "${p}"; status=$?; kill -0 "${p}" 2>/dev/null || break; done
  echo "pid ${p} exit ${status} $(date -Is)"; (( status == 0 )) || failed=1
done
exit "${failed}"
