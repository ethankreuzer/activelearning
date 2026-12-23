#!/bin/bash
# Stage 6 of MINIMOL_DET_KLADDER.md: the confirm arms for the other two surrogates at the chosen
# K = 1000, under the settled recipe (loss rtb, "." blocked, policy dropout on), two seeds each.
# Same wrapper shape as jobs/s3gfn_rtb_k300_4gpu.sh, but the model is per-arm, not fixed to
# smart47. Written 2026-12-15, after the smart47 ladder came out monotone in K (pool p99 4.46 at
# K=300, 4.62 at 500, 4.70 at 1000, both seeds, with median pairwise similarity flat at 0.13).
# This is not a K decision: it checks that decent53 and unique55 also reach a full 100,000-molecule
# pool inside the 500,000-attempt cap at K=1000, before three 10-round runs are queued on it.
#
# beta and the floor come from each model's own prior scores (scripts/k_ladder_params.py at K=1000,
# floor = 5th percentile), so they differ per arm and the ladder script computes them itself:
#
#   model      beta      floor    ideal log_z
#   smart47    1.478183  -11.6    -6.05   (the ladder's own value, reproduced)
#   decent53   1.356452  -73.2    -5.71
#   unique55   1.713002  -11.7    -6.52
#
# decent53's floor is deep because 5.61% of its prior molecules sit exactly on the pProp saturation
# clamp (-73.178), so its 5th percentile lands on that plateau; smart47 and unique55 have 2.5-3%
# there and clear it. Keeping the p5 rule for all three is deliberate (decided 2026-12-15): beta
# times floor depth is therefore about 99 on decent53 against about 18 on the other two, which
# REWARD_SHAPE_FLOOR_ABLATION.md says is the direction that collapsed its deep-floor arm. If the
# decent53 arms come back with poor validity or a capped pool, that is the first thing to suspect.
#
# log_z starts at each model's ideal value on the prior sample: log E_prior[exp(beta * max(r, floor))]
# over the same 83,811 molecules, the estimate that gave -6.05 at K=1000 on smart47.
#SBATCH --partition=short-unkillable
#SBATCH --gres=gpu:h100:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=3:00:00
#SBATCH --job-name=s3gfn_confirm_k1000
#SBATCH --output=slurm_logs/s3gfn_confirm_k1000_%j.out
set -uo pipefail
cd "${HOME}/activelearning"
export ENTRY=scripts/s3gfn_trace.py S3GFN_BLOCK_DOT=1
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES}"
mapfile -t CPUS < <(python3 -c "import os; print(*sorted(os.sched_getaffinity(0)), sep='\n')")
SHARE=$(( ${#CPUS[@]} / 4 )); JOB="${SLURM_JOB_ID}"; i=0; pids=()
trap 'echo "SIGTERM: waiting for the arms to flush"' TERM

run() {  # <model> <K> <seed> <suffix> <no dropout: 0|1> [overrides...]
  local model="$1" k="$2" seed="$3" suffix="$4" nodrop="$5"; shift 5
  local id="${JOB}_${i}" cpus; cpus="$(IFS=,; echo "${CPUS[*]:$(( i * SHARE )):${SHARE}}")"
  echo "${model} K=${k} seed=${seed} ${suffix}  log slurm_logs/ampc_klm_det_${id}.out"
  SLURM_JOB_ID="${id}" CUDA_VISIBLE_DEVICES="${GPUS[$i]}" OMP_NUM_THREADS="${SHARE}" \
    SLURM_CPUS_PER_TASK="${SHARE}" ARM_SUFFIX="${suffix}" S3GFN_NO_DROPOUT="${nodrop}" \
    taskset -c "${cpus}" bash jobs/k_ladder_minimol_det_mila.sh "${model}" "${k}" "${seed}" "$@" \
    > "slurm_logs/ampc_klm_det_${id}.out" 2> "slurm_logs/ampc_klm_det_${id}.err" &
  pids+=($!); i=$(( i + 1 ))
}

run decent53 1000 42 _nodot-rtb 0 sampler.loss=rtb sampler.initial_log_z=-5.71
run decent53 1000 43 _nodot-rtb 0 sampler.loss=rtb sampler.initial_log_z=-5.71
run unique55 1000 42 _nodot-rtb 0 sampler.loss=rtb sampler.initial_log_z=-6.52
run unique55 1000 43 _nodot-rtb 0 sampler.loss=rtb sampler.initial_log_z=-6.52

failed=0
for p in "${pids[@]}"; do
  while :; do wait "${p}"; status=$?; kill -0 "${p}" 2>/dev/null || break; done
  echo "pid ${p} exit ${status} $(date -Is)"; (( status == 0 )) || failed=1
done
exit "${failed}"
