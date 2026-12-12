#!/bin/bash
# Redraw every figure in this folder from the arms on disk.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
for script in plot_*.py; do
  echo "== ${script}"
  /home/mila/k/kreuzere/activelearning/.venv/bin/python "${script}"
done
