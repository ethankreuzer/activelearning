#!/bin/bash
# Score GIBBON on the 59,226-molecule reporting half for the three chosen GPs, without refitting.
#
#   sbatch --array=0-2 jobs/gibbon_report_half_mila.sh        # 0 = ExactGP, 1 = PLL, 2 = ELBO
#
# Restores each arm's surrogate_state.pt (--load-state) and scores the set built by
# scripts/build_val_screen_report_set.py, with the same acquisition seed, chunk sizes and config
# overrides as the arm itself. The acquisition's max-values are drawn from the training data
# (TrainDataCandidateSetSpec, seed 42), so the score of a molecule does not depend on which set it
# is scored with. gp_molformer_set and olivier_invitro are rescored in the same process so the Prior
# shares the acquisition. Outputs: outputs/ampc/gibbon_report59k/<arm>/eval/*.csv
#
#SBATCH --partition=main
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --job-name=gibbon_report59k
#SBATCH --output=slurm_logs/gibbon_report59k_%A_%a.out
#SBATCH --error=slurm_logs/gibbon_report59k_%A_%a.err

set -euo pipefail
cd /home/mila/k/kreuzere/activelearning
source .venv/bin/activate
mkdir -p slurm_logs
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CACHE=cache/ampc/exact_dkl_top_n
COMMON=("dataset.initial_data.path=data/ampc_svgpscale_20000.csv"
        "surrogate.encoder.feature_cache_path=${CACHE}/svgpscale_20000.npy")
case "${SLURM_ARRAY_TASK_ID:?}" in
  0) NAME=exact; CONFIG=config/ampc/exact_gp_sweep.yaml; CHUNK=128
     STATE=outputs/ampc/exact_gp_sweep/n20000_on_pinned/surrogate_state.pt
     OVERRIDES=("surrogate.lengthscale_prior=true" "surrogate.constant_kernel=false") ;;
  1) NAME=pll; CONFIG=config/ampc/variational_gp_sweep.yaml; CHUNK=256
     STATE=outputs/ampc/variational_gp_sweep/n20000_pll_on_s10000/surrogate_state.pt
     OVERRIDES=("surrogate.training_params.variational_objective=PredictiveLogLikelihood"
                "surrogate.lengthscale_prior=true" "surrogate.training_params.epochs=2000" "surrogate.num_inducing=1024") ;;
  2) NAME=elbo; CONFIG=config/ampc/variational_gp_sweep.yaml; CHUNK=256
     STATE=outputs/ampc/variational_gp_sweep/n20000_elbo_on_s10000/surrogate_state.pt
     OVERRIDES=("surrogate.training_params.variational_objective=VariationalELBO"
                "surrogate.lengthscale_prior=true" "surrogate.training_params.epochs=2000" "surrogate.num_inducing=1024") ;;
  *) echo "array index must be 0-2" >&2; exit 2 ;;
esac

OUT=outputs/ampc/gibbon_report59k/${NAME}
nvidia-smi --query-gpu=name,memory.total --format=csv
uv run --no-sync python -m scripts.exact_dkl_top_n "${CONFIG}" "${OVERRIDES[@]}" "${COMMON[@]}" \
  --load-state "${STATE}" \
  --output-dir "${OUT}" \
  --cache-dir "${CACHE}" \
  --eval-chunk-size 5000 \
  --score-chunk-size "${CHUNK}" \
  --acquisition-seed 42 \
  --extra-set ampc_val_screen_232k_report \
  --overwrite \
  --run-name "gibbon-report59k-${NAME}-${SLURM_JOB_ID:-local}"
echo "Scored into ${OUT}/eval/"
