#!/bin/bash
# Paper table "field-energy spectrum under refinement": lambda_min, lambda_max per norm and weight on n x n meshes,
# beta = (0.5, 1) on (0,1)^2, p = 2, dp = 2, C = 1.6, inherited weight from the 4 x 4 base mesh.
source "$(dirname "$(realpath "$0")")/common.sh"
CFGS="graph:const:1 graph:ts:1 graph:inherit:1 separable:ts:1 separable:const:1 separable:inherit:1 l2:ts:1"   # norm:weight:alpha0
NS=${NS:-"4 8 16"}
for c in $CFGS; do IFS=: read norm w a <<< "$c"
  for n in $NS; do
    run $norm-$w-n$n --solution=zero --spectrum --norm=$norm --weight=$w --alpha0=$a --C=1.6 --baseNx=4 --baseNt=4 \
        --b=0.5 --nx=$n --nt=$n --p=2 --dp=2
  done
done
wait
{
  echo "# norm weight | n: lambda_min lambda_max"
  for c in $CFGS; do IFS=: read norm w a <<< "$c"
    line="$norm $w |"
    for n in $NS; do line+=" n=$n: $(value lambda_min $norm-$w-n$n) $(value lambda_max $norm-$w-n$n)"; done
    echo "$line"
  done
} | tee "$OUT/summary.txt"
