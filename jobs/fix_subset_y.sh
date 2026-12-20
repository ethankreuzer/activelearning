#!/bin/bash
# Repair y in the balanced and SVGP-scaling subsets of the 10M AmpC library by
# SMILES lookup into data/10M_unif_random_subset_fixed_y.csv. Streams two ~700 MB
# CSVs; memory stays small. No GPU. Writes <name>_fixed_y.csv/.json beside each
# input and nothing at all if any guard fails (see scripts/fix_subset_y.py).
#
#   sbatch jobs/fix_subset_y.sh
#SBATCH --cpus-per-task=1
#SBATCH --mem=3000M
#SBATCH --time=0:30:00
#SBATCH --job-name=fix_subset_y
#SBATCH --account=def-yvesbrun_cpu
#SBATCH --output=slurm_logs/fix_subset_y_%j.out
#SBATCH --error=slurm_logs/fix_subset_y_%j.err
cd /home/ethankrz/activelearning

source .venv/bin/activate

export PYTHONUNBUFFERED=1

python scripts/fix_subset_y.py \
    data/ampc_balanced_25000.csv \
    data/ampc_balanced_n40000_39999.csv \
    data/ampc_svgpscale_50000.csv \
    data/ampc_svgpscale_100000.csv \
    data/ampc_svgpscale_300000.csv
