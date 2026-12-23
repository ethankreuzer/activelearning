#!/bin/bash
# The K = 300 and K = 500 rungs of the RTB / "." blocked ladder for decent53 and unique55, two
# seeds each, so that both surrogates have the same K grid as smart47 (300, 500, 1000). The K = 1000
# arms already ran (jobs/s3gfn_confirm_k1000_4gpu.sh). Same recipe as that script: loss rtb, "."
# blocked, policy dropout on, the trace entry point, one arm per H100.
#
# Each arm is <model>:<K>:<seed>:<ideal log_z>. beta and the floor are derived per arm by
# jobs/k_ladder_minimol_det_mila.sh from the model's own prior scores; the log_z start is the
# ideal value log E_prior[exp(beta * max(r, floor))] over the same 83,811 prior molecules, computed
# with those beta and floor. The same estimate reproduces smart47's -5.43 / -5.71 / -6.05 and the
# K = 1000 values used by the confirm arms (decent53 -5.71, unique55 -6.52).
#
#   sbatch jobs/s3gfn_rtb_other_models_4gpu.sh decent53:300:42:-5.128 decent53:300:43:-5.128 \
#          decent53:500:42:-5.384 decent53:500:43:-5.384
#   sbatch jobs/s3gfn_rtb_other_models_4gpu.sh unique55:300:42:-5.819 unique55:300:43:-5.819 \
#          unique55:500:42:-6.128 unique55:500:43:-6.128
#SBATCH --partition=short-unkillable
#SBATCH --gres=gpu:h100:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=3:00:00
#SBATCH --job-name=s3gfn_rtb_other
#SBATCH --output=slurm_logs/s3gfn_rtb_other_%j.out
set -uo pipefail
cd "${HOME}/activelearning"
if (( $# < 1 || $# > 4 )); then echo "usage: $0 <model:K:seed:log_z> (one to four)" >&2; exit 2; fi
export ENTRY=scripts/s3gfn_trace.py S3GFN_BLOCK_DOT=1
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES}"
if (( ${#GPUS[@]} < $# )); then echo "only ${#GPUS[@]} GPU(s) for $# arms" >&2; exit 2; fi
mapfile -t CPUS < <(python3 -c "import os; print(*sorted(os.sched_getaffinity(0)), sep='\n')")
SHARE=$(( ${#CPUS[@]} / 4 )); JOB="${SLURM_JOB_ID}"; pids=()
trap 'echo "SIGTERM: waiting for the arms to flush"' TERM

i=0
for spec in "$@"; do
  IFS=':' read -r model k seed logz <<< "${spec}"
  id="${JOB}_${i}"
  cpus="$(IFS=,; echo "${CPUS[*]:$(( i * SHARE )):${SHARE}}")"
  echo "${model} K=${k} seed=${seed} log_z=${logz}  log slurm_logs/ampc_klm_det_${id}.out"
  SLURM_JOB_ID="${id}" CUDA_VISIBLE_DEVICES="${GPUS[$i]}" OMP_NUM_THREADS="${SHARE}" \
    SLURM_CPUS_PER_TASK="${SHARE}" ARM_SUFFIX=_nodot-rtb S3GFN_NO_DROPOUT=0 \
    taskset -c "${cpus}" bash jobs/k_ladder_minimol_det_mila.sh "${model}" "${k}" "${seed}" \
      sampler.loss=rtb "sampler.initial_log_z=${logz}" \
    > "slurm_logs/ampc_klm_det_${id}.out" 2> "slurm_logs/ampc_klm_det_${id}.err" &
  pids+=($!); i=$(( i + 1 ))
done

failed=0
for p in "${pids[@]}"; do
  while :; do wait "${p}"; status=$?; kill -0 "${p}" 2>/dev/null || break; done
  echo "pid ${p} exit ${status} $(date -Is)"; (( status == 0 )) || failed=1
done
exit "${failed}"
