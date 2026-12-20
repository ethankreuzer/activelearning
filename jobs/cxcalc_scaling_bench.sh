#!/bin/bash
# Does docking throughput have to collapse when we parallelize? One exclusive
# Nibi CPU node, ligbuild at 24/48/96/192 concurrent calls, stock cxcalc
# launcher against the direct-java wrapper.
#
#   sbatch jobs/cxcalc_scaling_bench.sh
#
# WHAT THIS DECIDES
# -----------------
# NIBI_LIGBUILD_SCALING.md (2026-10-05) measured per-call cost rising with
# concurrency -- 78 s median at 48-way, 162 s at 96-way, and 3/192 surviving at
# 192-way -- and attributed it to kernel time spent in the freechem cxcalc
# install4j launcher, which creates ~575 processes per call before starting
# Java. ligbuild calls cxcalc twice per call, so a one-molecule ligbuild call
# pays that twice. I/O wait was 0 in every phase, so this was never a
# filesystem problem.
#
# ~/dock/cxcalc_fast execs the same JVM and main class directly with a wildcard
# classpath, creating one process instead of ~575, and is selected purely
# through ligbuild's own `cxcalc_exe` parameter -- the freechem tree, which
# belongs to another group member, is not touched.
#
# If the wrapper's system-time-per-call stays flat from 24 to 192 while stock's
# climbs, the 48-worker cap can be lifted and Dock3Oracle needs a one-line
# change (write cxcalc_exe into the custom_parms.json it already writes). If
# the wrapper curve climbs too, the launcher is not the whole story and the
# next suspects are ligbuild's own mp.Pool(mp.cpu_count()) -- which forks one
# worker per machine core, 192 on this node, for a single-molecule call, twice
# per call -- and the per-molecule corina/amsol/OpenEye stages.
#
# RESOURCES
# ---------
# One whole node for up to 1.5 h. Whole-node and exclusive because the measured
# quantity is node-wide CPU time from /proc/stat: a co-tenant job would be
# charged to these numbers. The 192-way stock cell is expected to burn its full
# 300 s cap and mostly fail; that failure is the measurement, not a wasted cell.
#
# This is the only size that answers the question, but if the queue wait is too
# long, the ladder and arms are configurable:
#
#   CONCURRENCY=24,48 ARMS=stock,wrapper sbatch --cpus-per-task=48 \
#       --time=00:40:00 jobs/cxcalc_scaling_bench.sh
#
#SBATCH --job-name=cxcalc_scaling_bench
#SBATCH --account=def-mailhoto_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/cxcalc_scaling_bench_%j.out
#SBATCH --error=slurm_logs/cxcalc_scaling_bench_%j.err

set -euo pipefail

CONCURRENCY="${CONCURRENCY:-24,48,96,192}"
ARMS="${ARMS:-stock,wrapper}"
SMILES_CSV="${SMILES_CSV:-data/dock_scaling_top1000.csv}"
WRAPPER="${WRAPPER:-/home/ethankrz/dock/cxcalc_fast}"
DOCKENV="${DOCKENV:-/home/ethankrz/dock/dockenv_nibi.sh}"

cd "${SLURM_SUBMIT_DIR:-/home/ethankrz/activelearning}"
mkdir -p slurm_logs analyze_cxcalc_scaling

OUT="analyze_cxcalc_scaling/cxcalc_scaling_${SLURM_JOB_ID}.json"

echo "node          : $(hostname)"
echo "cores visible : $(nproc)"
echo "SLURM_TMPDIR  : ${SLURM_TMPDIR}"
echo "arms          : ${ARMS}"
echo "concurrency   : ${CONCURRENCY}"
echo "output        : ${OUT}"
echo

# Only the standard library is used, so no venv and no wheelhouse install: the
# benchmark drives ligbuild through `bash -c 'source dockenv && ligbuild ...'`
# subprocesses, exactly as Dock3Oracle does, and never imports the dock
# toolchain itself.
module load python/3.11

python3 scripts/cxcalc_scaling_bench.py \
    --smiles-csv "${SMILES_CSV}" \
    --smiles-column SMILE \
    --concurrency "${CONCURRENCY}" \
    --arms "${ARMS}" \
    --dockenv "${DOCKENV}" \
    --wrapper "${WRAPPER}" \
    --ligbuild-timeout 150 \
    --call-timeout 300 \
    --out "${OUT}"

echo
echo "Results: ${OUT}"
