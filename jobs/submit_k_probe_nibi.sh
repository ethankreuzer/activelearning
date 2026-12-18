#!/bin/bash
# K probe: does K = 300 or K = 1000 give the better DOCKED hit rate? Prints the sbatch
# commands; SUBMIT=1 runs them. Six arms, each one round of active learning on Nibi.
#
#   bash jobs/submit_k_probe_nibi.sh            # print the six commands
#   SUBMIT=1 bash jobs/submit_k_probe_nibi.sh   # submit them
#
# KS, SEEDS, DOCKS, MODEL, TIME change the grid, e.g. KS="300 500 1000" to add the middle
# rung or DOCKS=2500 to halve the docking. An arm whose round has finished is skipped, so
# this can be rerun after a failure; resubmitting an unfinished arm continues it.
#
# ONE SBATCH PER ARM: six independent jobs, each on its own H100, queued separately and
# running in parallel as the scheduler allows. Submit the first arm on its own and let it
# get going -- it builds the ~5 GB graph cache in cache/minimol_refit/ that the rest reuse.
#
# WHY THIS EXISTS. The earlier pair (k300-smart47 at K = 300, test-smart47 at K = 1000)
# docked 1,000 molecules on one seed each and gave 30.8% against 42.0% at pProp >= 3.5.
# Docking noise was never the limit there: at 1,000 docks the binomial standard error is
# about 1.5 points against an 11-point gap. SEED spread was the limit, and one seed per
# rung cannot measure it. So this probe buys seeds, not docks.
#
# WHAT IT CONTROLS FOR. Round 1 refits nothing: every arm starts from the same base
# checkpoint, data/minimol_refit/models/<model>.pt, and scores the same prior set. K and
# runtime.seed are therefore the only differences between arms. Keep it at one round --
# from round 2 the surrogate is refit on that arm's own docked labels and the comparison
# stops being about K.
#
# THE REWARD SCALE IS DERIVED IN-LOOP, NOT HAND-PASSED. config/ampc/refit_minimol_al.yaml
# sets sampler.reward_calibration, so beta, the floor and the starting log_z are rederived
# every round from K on the prior set, and log_z_offset = -2.0 is applied to the log_z
# estimate. That is the standing rule, and the path that applies it is the one the Mila K
# ladder bypassed: those arms hand-passed sampler.initial_log_z at the prior estimate with
# no offset, which let the policy park probability on molecules that never end. Do not add
# a sampler.initial_log_z override here -- it would reintroduce exactly that bug.
#
# HOW THE DOCK SET IS CHOSEN. selector.DiverseStratifiedSelector, unchanged from the
# multi-round runs: 70% taken down the predicted-pProp ranking while skipping anything
# within Tanimoto 0.7 of a molecule already picked, and 30% drawn at random from bands of
# predicted pProp (edges 1.0/2.0/3.0) below the lowest of those picks, with skip_observed
# so nothing already in the archive is docked again. It is NOT pure diverse greedy. The
# 30% is deliberately weak and dilutes the headline hit rate, and the bands below the
# lowest diverse pick sit at different places for different K, so SPLIT THE ANALYSIS BY
# selection_part in scored_samples.csv: the diverse part answers whether the top of the
# ranking docks better, the stratified part is the calibration check across the range.
#
# READING THE RESULT. Compare per-seed, paired on the seed, and report the spread across
# seeds rather than the binomial interval. With three seeds a rank test cannot beat
# p = 0.10 even if every K = 1000 arm lands above every K = 300 arm, so treat a clean
# separation as suggestive and say so; a fourth seed (SEEDS="42 43 44 45") takes it
# to p = 0.029.
set -euo pipefail
cd "${AL_REPO:-${HOME}/activelearning}"

MODEL="${MODEL:-smart47}"
DOCKS="${DOCKS:-5000}"
ROUNDS=1
# One round needs about 2-3 h (1.2 h of training, ~15 min generating the 200k pool, then the
# docking array). jobs/refit_minimol_al_nibi.sh asks for 48 h because it is built for 15-round
# runs; asking for that here only costs queue position, so override it on the sbatch line.
TIME="${TIME:-8:00:00}"

run() {
  echo "$*"
  if [[ "${SUBMIT:-0}" == "1" ]]; then "$@"; fi
}

for k in ${KS:-300 1000}; do
  for seed in ${SEEDS:-42 43 44}; do
    name="kprobe-${MODEL}-K${k}-s${seed}"
    if [[ -n "$(find "outputs/ampc/refit_minimol_al/${name}/checkpoint" -name finished.pkl 2>/dev/null)" ]]; then
      echo "skip ${name} (round finished)"
      continue
    fi
    run sbatch "--job-name=kprobe_K${k}_s${seed}" "--time=${TIME}" jobs/refit_minimol_al_nibi.sh \
      "${name}" "${MODEL}" "${k}" "${ROUNDS}" "${DOCKS}" "runtime.seed=${seed}"
  done
done

echo
echo "Six arms: K = ${KS:-300 1000}, seeds ${SEEDS:-42 43 44}, ${DOCKS} docks each, model ${MODEL}."
echo "Outputs in outputs/ampc/refit_minimol_al/kprobe-${MODEL}-K<K>-s<seed>/."
echo "Docked values are dock3_pprop in round_history.jsonl; selection_part is in"
echo "artifacts/acquisition/general/round_0001/scored_samples.csv."
