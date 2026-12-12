#!/bin/bash
# The stages of the deterministic MiniMol K ladder, in order. Prints the sbatch commands;
# SUBMIT=1 runs them. Check each stage before starting the next.
#
#   bash jobs/submit_minimol_det.sh checkpoints    # retrain the three surrogates, keep weights
#   bash jobs/submit_minimol_det.sh prior          # score the prior set with each
#   python scripts/compare_det_reward_curves.py    # does one K mean the same for all three?
#   bash jobs/submit_minimol_det.sh smoke          # one short arm end to end
#   bash jobs/submit_minimol_det.sh ladder         # smart47, K = 300 500 1000, seeds 42 43
#   bash jobs/submit_minimol_det.sh confirm <K>    # decent53 and unique55 at the chosen K
#
# MODEL, KS and SEEDS (space-separated) change the ladder, e.g. KS="100" to add a lower rung.
# An arm whose pool exists is skipped, so a stage can be rerun after a failure.
set -euo pipefail
cd "${HOME}/activelearning"

run() {
  echo "$*"
  if [[ "${SUBMIT:-0}" == "1" ]]; then "$@"; fi
}
arm() {  # model K seed
  local label="minimol-det-$1"
  [[ "${DESALT:-1}" == "1" ]] && label="${label}-desalt"
  if compgen -G "outputs/ampc/k_ladder_minimol_det/kladder_${label}_K$2_s$3_steps5000/generated_pool_round_*.csv" > /dev/null; then
    echo "skip $1 K=$2 seed $3 (pool exists)"
  else
    run sbatch "--job-name=klm_det_$1_K$2_s$3" jobs/k_ladder_minimol_det_mila.sh "$1" "$2" "$3"
  fi
}

case "${1:-}" in
  checkpoints) run sbatch --chdir="${HOME}/finetune_minimol" "${HOME}/finetune_minimol/scripts/train_al_models.sbatch" ;;
  prior) run sbatch jobs/minimol_det_prior_mila.sh ;;
  smoke) run sbatch --export=ALL,SMOKE=1 --time=1:00:00 --job-name=klm_det_smoke jobs/k_ladder_minimol_det_mila.sh "${MODEL:-smart47}" 300 42 ;;
  ladder)
    for seed in ${SEEDS:-42 43}; do
      for k in ${KS:-300 500 1000}; do arm "${MODEL:-smart47}" "${k}" "${seed}"; done
    done ;;
  confirm)
    [[ "${2:-}" =~ ^[0-9]+$ ]] || { echo "usage: $0 confirm <K>" >&2; exit 2; }
    for model in decent53 unique55; do arm "${model}" "$2" 42; done ;;
  *) sed -n '2,16p' "$0" >&2; exit 2 ;;
esac
