#!/bin/bash
# Cross-cluster surrogate check: restore the svgp300k state and score a fixed
# molecule set, for diffing against the same run on the other cluster.
#
#   sbatch jobs/compare_surrogate_across_clusters.sh <out.csv> [--smiles-from <file>]
#
# One GPU because the config asks for cuda and the MiniMol encoder runs there;
# the work itself is minutes (restore, one acquisition update over the 100,000
# max-value support, then ~1,000 scored molecules).
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=0:40:00
#SBATCH --job-name=xcluster_surrogate
#SBATCH --account=def-yvesbrun_gpu
#SBATCH --output=slurm_logs/xcluster_surrogate_%j.out
#SBATCH --error=slurm_logs/xcluster_surrogate_%j.err

set -euo pipefail

OUT="${1:-}"
if [[ -z "${OUT}" ]]; then
  echo "usage: sbatch jobs/compare_surrogate_across_clusters.sh <out.csv> [extra args]" >&2
  exit 2
fi
shift

cd /home/ethankrz/activelearning
source .venv/bin/activate
export PYTHONUNBUFFERED=1
mkdir -p slurm_logs

uv run --no-sync python scripts/compare_surrogate_across_clusters.py \
  config/ampc/reward_shape_svgp300k.yaml \
  --out "${OUT}" \
  "$@"
