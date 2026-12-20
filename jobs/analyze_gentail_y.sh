#!/bin/bash
# What is the gentail molecules' y under the corrected score -> pProp table?
# Analysis only, ~50k observation rows plus the 10M SMILES (for the library
# exclusion). No GPU. Writes analyze_gentail_y/{summary.json,gentail_new_y.csv}.
#
#   sbatch jobs/analyze_gentail_y.sh
#SBATCH --cpus-per-task=1
#SBATCH --mem=6000M
#SBATCH --time=0:15:00
#SBATCH --job-name=gentail_y
#SBATCH --account=def-yvesbrun_cpu
#SBATCH --output=slurm_logs/gentail_y_%j.out
#SBATCH --error=slurm_logs/gentail_y_%j.err
cd /home/ethankrz/activelearning

source .venv/bin/activate

export PYTHONUNBUFFERED=1

uv run --no-sync python scripts/analyze_gentail_y.py
