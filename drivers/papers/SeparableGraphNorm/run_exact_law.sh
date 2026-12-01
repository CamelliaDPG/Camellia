#!/bin/bash
# Paper table "exact law": lambda_min of the field energy (graph norm, constant alpha) against mu/(mu+alpha),
# mu = (pi/(2 tau_max))^2, tau_max = longest transit time.  8x8 mesh, p = 3, dp = 3 (ample enrichment).
source "$(dirname "$(realpath "$0")")/common.sh"
CASES="sq:0.5:1:1 half:0.5:1:0.5 fast:2:1:1 wide:0.25:2:1 diag:1:1:1"   # tag:b:X:T
ALPHAS="0.1 1 10 100"
for c in $CASES; do IFS=: read tag b X T <<< "$c"
  for a in $ALPHAS; do
    run $tag-a$a --solution=zero --spectrum --norm=graph --weight=const --alpha0=$a --b=$b --X=$X --T=$T --nx=8 --nt=8 --p=3 --dp=3
  done
done
wait
{
  echo "# case b X T tau_max mu | alpha: computed / predicted mu/(mu+alpha)"
  for c in $CASES; do IFS=: read tag b X T <<< "$c"
    line=$(awk -v b=$b -v X=$X -v T=$T 'BEGIN{tau=(X/b<T)?X/b:T; mu=(3.14159265358979/(2*tau))^2; printf "%s %s %s %s %.3f %.4f |", "'$tag'", b, X, T, tau, mu}')
    for a in $ALPHAS; do
      lam=$(value lambda_min $tag-a$a)
      line+=$(awk -v b=$b -v X=$X -v T=$T -v a=$a -v l=$lam 'BEGIN{tau=(X/b<T)?X/b:T; mu=(3.14159265358979/(2*tau))^2; printf " a=%s: %.4f / %.4f", a, l, mu/(mu+a)}')
    done
    echo "$line"
  done
} | tee "$OUT/summary.txt"
