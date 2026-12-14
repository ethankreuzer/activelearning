#!/bin/bash
# Redraw every figure in this folder from the arms on disk.
# The figures here are the arms that could still write salts. For those with the "." token blocked:
#   MINIMOL_LADDER_SUFFIX=_nodot MINIMOL_FIG_OUT="$PWD/dot-blocked" bash make_all.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
for script in plot_*.py; do
  echo "== ${script}"
  /home/mila/k/kreuzere/activelearning/.venv/bin/python "${script}"
done
