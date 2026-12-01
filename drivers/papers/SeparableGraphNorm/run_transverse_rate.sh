#!/bin/bash
# Paper, Conjecture "no L^2-uniform weight for the separable norm": lambda_min of the field energy for graph-oplus with a
# constant weight under uniform refinement, n = 4 .. 32, beta = (0.5, 1), p = 2, dp = 2; factor per halving.
# The n = 32 runs are dense eigenproblems with about 4000 field and 4200 trace unknowns (a few minutes, ~1 GB).
source "$(dirname "$(realpath "$0")")/common.sh"
ALPHAS="1 100"; NS="4 8 16 32"
for a in $ALPHAS; do for n in $NS; do
  run sep-a$a-n$n --solution=zero --spectrum --norm=separable --weight=const --alpha0=$a --b=0.5 --nx=$n --nt=$n --p=2 --dp=2
done; done
wait
{
  echo "# alpha | n: lambda_min (factor per halving)"
  for a in $ALPHAS; do
    line="$a |"; prev=""
    for n in $NS; do
      l=$(value lambda_min sep-a$a-n$n)
      f=$([ -n "$prev" ] && awk -v p=$prev -v l=$l 'BEGIN{printf "%.2f", p/l}' || echo "-")
      line+=" n=$n: $l ($f)"; prev=$l
    done
    echo "$line"
  done
} | tee "$OUT/summary.txt"
