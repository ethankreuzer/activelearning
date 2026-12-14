#!/bin/bash
# The GPU test of the MiniMol refit (scripts/refit_minimol.py), in two array tasks:
#   0  smart47 on the base set alone; its best val objective must be 4.2905, the sweep's
#   1  two docked rounds prepared, then smart47 refitted on the base set plus both
# Task 1 takes the rounds' CSVs as arguments: sbatch jobs/refit_minimol_test_mila.sh R1.csv R2.csv
#SBATCH --job-name=refit_minimol_test
#SBATCH --partition=main
#SBATCH --array=0-1
#SBATCH --gres=gpu:a100l:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=3:00:00
#SBATCH --output=slurm_logs/refit_minimol_test_%A_%a.out
set -euo pipefail
cd "${AL_REPO:-${HOME}/activelearning}"
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
for attempt in 1 2 3 4 5; do
  if .venv/bin/python -c "import scipy.linalg, rdkit.Chem, rdkit.Geometry, pydantic, torch, graphium.features, minimol, activelearning.main" >/dev/null; then
    break
  fi
  echo "import check ${attempt} failed on $(hostname) at $(date -Is)" >&2
  if [[ "${attempt}" == "5" ]]; then exit 3; fi
  sleep 60
done

OUT=outputs/ampc/refit_minimol_test
HP=config/ampc/minimol_refit/smart47.yaml
run() { .venv/bin/python scripts/refit_minimol.py "$@"; }
if [[ "${SLURM_ARRAY_TASK_ID}" == "0" ]]; then
  run refit "${HP}" --out "${OUT}/rounds0"
else
  run prepare "$1" --out "${OUT}/round_01"
  run prepare "$2" --out "${OUT}/round_02" --earlier "${OUT}/round_01"
  run refit "${HP}" --out "${OUT}/rounds2" --docked "${OUT}/round_01" "${OUT}/round_02"
fi
