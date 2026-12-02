#!/bin/bash
# Parity of the MC-dropout MiniMol checkpoint across the two environments (see
# scripts/minimol_ucb_parity.py).   sbatch jobs/minimol_ucb_parity_mila.sh
#SBATCH --job-name=minimol_parity
#SBATCH --partition=main
#SBATCH --gres=gpu:a100l:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=1:00:00
#SBATCH --output=slurm_logs/minimol_parity_%j.out
set -euo pipefail
cd "${HOME}/activelearning"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
FT_PY="${HOME}/finetune_minimol/.venv/bin/python"
AL_PY="${HOME}/activelearning/.venv/bin/python"
D=outputs/ampc/minimol_ucb_parity
"$FT_PY" scripts/minimol_ucb_parity.py dump --code finetune --out $D/ref
"$FT_PY" scripts/minimol_ucb_parity.py dump --code finetune --out $D/ref_rerun
"$AL_PY" scripts/minimol_ucb_parity.py dump --code vendored --out $D/here
"$AL_PY" scripts/minimol_ucb_parity.py compare $D
