#!/bin/bash
# Sorban lefuttatja a hátralévő méréseket. A kész futások nem ismétlődnek,
# megszakítás után ugyanezzel a paranccsal folytatható.
cd "$(dirname "$0")" || exit 1
set -x
python -m unittest test_nrbc
python experiments.py compare --time 60 --sizes 50 --graphs 3 --jobs 3 --out results_60s
python summarize.py results_60s/compare.csv
python experiments.py pls --sizes 20 50 --graphs 3 --jobs 3 --out results_pls
python summarize.py results_pls/pls.csv
echo "KÉSZ"
