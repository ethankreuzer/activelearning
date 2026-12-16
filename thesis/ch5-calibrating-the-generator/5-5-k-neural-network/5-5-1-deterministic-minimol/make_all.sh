#!/bin/bash
# Redraw every figure in this folder from the deterministic-MiniMol arms on disk, with the "." token blocked.
# (The same arms with the token allowed, before the fix, are only drawn in 5.2: ../../5-2-first-ladders/.)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export MINIMOL_LADDER_SUFFIX=_nodot
for script in plot_*.py; do
  echo "== ${script}"
  /home/mila/k/kreuzere/activelearning/.venv/bin/python "${script}"
done
