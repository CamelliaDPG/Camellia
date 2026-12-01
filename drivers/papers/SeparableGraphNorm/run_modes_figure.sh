#!/bin/bash
# Paper figure "lowest field-energy eigenmodes": cell means of the lowest eigenmode of (S_f, M_f) per test norm and weight,
# beta = (0.5, 1) on (0,1)^2, 16 x 16 mesh, p = 2, dp = 2, C = 1.6, inherited weight from the 4 x 4 mesh.
# Writes $OUT/<norm>-<weight>-modes.csv and, if matplotlib is available ($PYTHON, default python3), $OUT/lowest-energy-modes.png.
source "$(dirname "$(realpath "$0")")/common.sh"
CFGS="graph:const graph:ts graph:inherit separable:ts separable:const separable:inherit"
for c in $CFGS; do IFS=: read norm w <<< "$c"
  run $norm-$w-modes --solution=zero --spectrum --norm=$norm --weight=$w --alpha0=1 --C=1.6 --baseNx=4 --baseNt=4 \
      --b=0.5 --nx=16 --nt=16 --p=2 --dp=2 --modesFile="$OUT/$norm-$w-modes.csv" --numModes=3
done
wait
args=()
for c in $CFGS; do IFS=: read norm w <<< "$c"; args+=("$norm $w=$OUT/$norm-$w-modes.csv"); done
${PYTHON:-python3} "$(dirname "$(realpath "$0")")/plot_modes.py" "$OUT/lowest-energy-modes.png" "${args[@]}" \
  || echo "plot skipped (needs matplotlib); the CSV files are in $OUT"
