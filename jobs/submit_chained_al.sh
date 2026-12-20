#!/bin/bash
# Run a multi-round active-learning run as a CHAIN of short Slurm jobs instead of one long one.
# Prints the sbatch commands; SUBMIT=1 runs them.
#
#   bash jobs/submit_chained_al.sh jobs/refit_minimol_al_nibi.sh myrun smart47 1000 10 5000
#   JOBS=5 TIME=8:00:00 SUBMIT=1 bash jobs/submit_chained_al.sh jobs/refit_minimol_al_nibi.sh \
#     alchain-smart47-s42 smart47 1000 10 5000 runtime.seed=42
#
# JOBS, TIME, NAME and SBATCH_ARGS change the chain; everything after the job script is passed
# to it untouched, so this works with jobs/refit_minimol_al_nibi.sh, jobs/gp_multi_round_al_nibi.sh
# or any later one, whatever order their own arguments are in.
#
# WHY THIS EXISTS. A 10-round run is days of work, so one job has to ask for days of wall clock
# and then waits in the queue for a slot that large. The rounds are separable pieces of work, so
# the same run can be done by several short jobs that each pick up where the last one stopped.
# Five 8-hour jobs reach the front of the queue long before one 48-hour job does.
#
# HOW IT WORKS: NO CODE CHANGE, AND NO ROUND COUNT PER JOB. Every job in the chain runs the
# IDENTICAL command -- the same one you would have submitted on its own, carrying the FULL round
# count. src/activelearning/round_checkpoint.py replays the rounds already finished and continues
# from there, so each job does as many rounds as fit in its wall clock and the next one carries
# on. A job that starts after the target is reached replays, finds nothing left to do and exits
# in about three minutes. Surplus jobs are therefore cheap: pick JOBS high enough that the chain
# cannot run out before the rounds do, rather than trying to predict rounds per job.
#
# WHAT MAKES THIS SAFE. The checkpoint holds every piece of state that crosses a round boundary.
# S3GFNSampler.get_resume_state() is four scalars -- the round index, beta, the log-score floor
# and the starting log_z -- because the surrogate and the policy are retrained from scratch every
# round, so nothing that matters lives only in memory. Every checkpoint file is written under a
# temporary name and renamed, so a file that exists is complete. Continuing is the same operation
# as the "submit the same command again" that the job scripts already document; this script only
# automates it, and changes nothing about how a round runs.
#
# WHY afterany AND NOT afterok. A job killed by its wall clock in the middle of a round exits
# non-zero. Here that is the normal case, not a failure, so the next job must still start -- it
# regenerates and redocks the round that was cut short. The price of afterany is that a run which
# fails for a real reason (a bad override, a missing file) burns the rest of the chain, at about
# three minutes each. Set DEPEND=afterok to stop the chain on the first non-zero exit instead,
# but then a wall-clock kill also stops it, which defeats the point.
#
# WHAT IT COSTS. Measured on kprobe-smart47-K1000-s42: the process took 6,392.9 s while the round
# itself took 6,223.3 s, so a job pays about 170 s of startup, under 3% of one round. Replaying
# finished rounds is not the cost -- adding a finished round's observations back took 8.6 ms.
# Against that, every job in the chain asks for TIME rather than days of wall clock.
#
# SIZE TIME SO ROUNDS ARE RARELY CUT, RATHER THAN CHUNKING THE DOCKING. A round resumes only at
# its stage boundaries: the proposal is saved once the policy has trained and the pool has been
# generated, so a job killed during those 71 of the 104 minutes above loses them and the next job
# redoes them. Docking, 22 of those minutes, is the only stage with finer granularity, through
# checkpoint.oracle_chunk_size -- but each chunk is a SEPARATE Slurm array, submitted and waited
# on in turn, because SlurmDock3Oracle.query submits one array per call with
# ceil(n / molecules_per_task) tasks. Chunking buys crash granularity by giving up parallelism
# and paying another CPU-queue wait per chunk: at 5,000 docks and molecules_per_task = 2,000,
# leaving it null runs one array of three tasks at once, where oracle_chunk_size = 500 would run
# ten arrays of one task in series. Leave it null unless a round docks tens of thousands of
# molecules, and then keep it a multiple of molecules_per_task. The cheaper protection is a TIME
# comfortably longer than one round, so that a kill is rare in the first place.
#
# DO NOT RUN TWO CHAINS FOR THE SAME RUN NAME. Two jobs sharing a checkpoint directory would
# generate and dock the same round twice. A chain is serial by construction; two chains are not.
# This script refuses to submit when a job of the same name is already queued or running; pass
# FORCE=1 only when you know the other job is not touching that directory.
set -euo pipefail
cd "${AL_REPO:-${HOME}/activelearning}"

usage="usage: [JOBS=n] [TIME=h:mm:ss] [NAME=x] [SUBMIT=1] bash jobs/submit_chained_al.sh <job_script> [args ...]"
if [[ $# -lt 1 ]]; then echo "${usage}" >&2; exit 2; fi

JOB_SCRIPT="$1"; shift
if [[ ! -f "${JOB_SCRIPT}" ]]; then echo "No such job script: ${JOB_SCRIPT}" >&2; exit 2; fi

JOBS="${JOBS:-5}"
TIME="${TIME:-8:00:00}"
DEPEND="${DEPEND:-afterany}"
# The run name is the first argument of jobs/refit_minimol_al_nibi.sh and the second of
# jobs/gp_multi_round_al_nibi.sh, so it cannot be read reliably. The default name is therefore a hash
# of the whole command: the same command twice is the same run and is refused while queued, and runs
# that differ in any argument (another run name, model or seed) get chains of their own, so several
# can be submitted at once. NAME overrides it.
NAME="${NAME:-alchain-$(basename "${JOB_SCRIPT}" .sh)-$(printf '%s\n' "$@" | md5sum | cut -c1-8)}"
if [[ ! "${JOBS}" =~ ^[1-9][0-9]*$ ]]; then echo "JOBS must be a positive integer." >&2; exit 2; fi
if [[ ! "${NAME}" =~ ^[A-Za-z0-9._-]+$ ]]; then echo "NAME must be [A-Za-z0-9._-]." >&2; exit 2; fi

# A second chain on the same checkpoint directory would dock the same round twice.
if [[ "${FORCE:-0}" != "1" ]] && command -v squeue >/dev/null; then
  existing="$(squeue -h -u "${USER}" -n "${NAME}" -o '%i' 2>/dev/null | tr '\n' ' ' || true)"
  if [[ -n "${existing// /}" ]]; then
    echo "A chain named ${NAME} is already queued or running (jobs: ${existing%% })." >&2
    echo "Wait for it, or pass a different NAME, or FORCE=1 if it cannot be the same run." >&2
    exit 2
  fi
fi

# Extra sbatch arguments, e.g. SBATCH_ARGS="--partition=long --gres=gpu:a100l:1" on Mila.
read -r -a extra <<<"${SBATCH_ARGS:-}"

echo "# ${JOBS} chained job(s), ${TIME} each, dependency ${DEPEND}, name ${NAME}"
echo "# command: ${JOB_SCRIPT} $*"
echo

previous=""
for (( i = 1; i <= JOBS; i++ )); do
  args=(--parsable "--job-name=${NAME}" "--time=${TIME}")
  if [[ -n "${previous}" ]]; then args+=("--dependency=${DEPEND}:${previous}"); fi
  if [[ ${#extra[@]} -gt 0 ]]; then args+=("${extra[@]}"); fi
  args+=("${JOB_SCRIPT}" "$@")

  echo "sbatch ${args[*]}"
  if [[ "${SUBMIT:-0}" == "1" ]]; then
    previous="$(sbatch "${args[@]}")"
    echo "  -> job ${previous}"
  else
    previous="<job${i}>"
  fi
done

echo
if [[ "${SUBMIT:-0}" == "1" ]]; then
  echo "Submitted. Watch with: squeue -u ${USER} -n ${NAME}"
  echo "Each job prints how many rounds are finished; the last one to run reports the total."
  echo "Stop the chain with: scancel -u ${USER} -n ${NAME}"
else
  echo "Dry run. Add SUBMIT=1 to submit."
fi
