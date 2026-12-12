#!/bin/bash
# The scored prior set behind beta and the floor, one array task per deterministic MiniMol model
# (scripts/minimol_det_prior.py). Needs the checkpoints of finetune_minimol/scripts/train_al_models.sbatch.
#
#   sbatch jobs/minimol_det_prior_mila.sh
#SBATCH --job-name=minimol_det_prior
#SBATCH --partition=main
#SBATCH --array=0-2%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=1:00:00
#SBATCH --output=slurm_logs/minimol_det_prior_%A_%a.out
set -euo pipefail
cd "${HOME}/activelearning"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
# Some Mila nodes fail now and then to open a shared library at import. Try the imports first,
# and start only once they succeed.
for attempt in 1 2 3 4 5; do
  if .venv/bin/python -c "import scipy.linalg, scipy.optimize, rdkit.Chem, rdkit.Geometry, pydantic, torch, graphium.features, minimol, activelearning.main" >/dev/null; then
    break
  fi
  echo "import check ${attempt} failed on $(hostname) at $(date -Is)" >&2
  if [[ "${attempt}" == "5" ]]; then exit 3; fi
  sleep 60
done

MODELS=(smart47 decent53 unique55)
.venv/bin/python scripts/minimol_det_prior.py "${MODELS[$SLURM_ARRAY_TASK_ID]}"
