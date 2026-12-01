#!/bin/bash
# Paper, Conjecture "no L^2-uniform weight for the separable norm": lambda_min of the field energy for graph-oplus with a
# constant weight under uniform refinement, beta = (0.5, 1), dp = 2, H1 order p = 2, 3, 4 (field degree q = p - 1);
# factor per halving.  Model prediction (paper): lambda_min ~ h^{2(q+1)/(q+2)}, factors 2^{4/3} = 2.52 (p = 2),
# 2^{3/2} = 2.83 (p = 3), 2^{8/5} = 3.03 (p = 4).
# Second part: the transverse wavelength of the lowest mode (p = 2, alpha = 1, n = 8, 16, 32), from the sign changes of
# its cell means along the mesh row nearest the outflow boundary t = 1; model: wavelength in cells ~ n^{1/3}.
# The p = 2, n = 32 runs are dense eigenproblems with ~4000 field and ~4200 trace unknowns (minutes, ~1 GB).
source "$(dirname "$(realpath "$0")")/common.sh"
ALPHAS="1 100"
NS_FOR () { case $1 in 2) echo "4 8 16 32" ;; *) echo "4 8 16" ;; esac; }
for p in 2 3 4; do for a in $ALPHAS; do for n in $(NS_FOR $p); do
  run sep-p$p-a$a-n$n --solution=zero --spectrum --norm=separable --weight=const --alpha0=$a --b=0.5 --nx=$n --nt=$n --p=$p --dp=2
done; done; done
for n in 8 16 32; do
  run modes-p2-n$n --solution=zero --spectrum --norm=separable --weight=const --alpha0=1 --b=0.5 --nx=$n --nt=$n --p=2 --dp=2 \
      --modesFile="$OUT/modes-p2-n$n.csv" --numModes=1
done
wait
{
  echo "# p alpha | n: lambda_min (factor per halving)"
  for p in 2 3 4; do for a in $ALPHAS; do
    line="p=$p alpha=$a |"; prev=""
    for n in $(NS_FOR $p); do
      l=$(value lambda_min sep-p$p-a$a-n$n)
      f=$([ -n "$prev" ] && awk -v p=$prev -v l=$l 'BEGIN{printf "%.2f", p/l}' || echo "-")
      line+=" n=$n: $l ($f)"; prev=$l
    done
    echo "$line"
  done; done
  echo "# lowest mode, p=2 alpha=1: n | sign changes along the top row | wavelength in cells"
  for n in 8 16 32; do
    read c m w <<< "$(${PYTHON:-python3} "$(dirname "$(realpath "$0")")/mode_wavelength.py" "$OUT/modes-p2-n$n.csv")"
    echo "n=$n | $c | $w"
  done
} | tee "$OUT/summary.txt"
