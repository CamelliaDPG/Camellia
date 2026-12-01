#!/bin/bash
# Paper tables "accuracy": relative L^2 error and ratio to the L^2 best approximation.
#   pulse:  u = exp(-((x - 0.5 t - 0.3)/0.12)^2), base 4 x 4 and its bisections in x, t, both, both twice, and 64 x 64
#   smooth: u = sin(pi x) e^{-t} + x t, uniform n = 4 .. 32 (rates)
# beta = (0.5, 1), p = 3 (field degree 2), dp = 2, C = 1.6, inherited weight from the 4 x 4 base mesh.
source "$(dirname "$(realpath "$0")")/common.sh"
CFGS="graph:const:1 graph:const:100 graph:ts:1 graph:inherit:1 separable:ts:1 separable:const:1 separable:inherit:1 l2:ts:1"
MESHES="base:4:4 x2:8:4 t2:4:8 xt2:8:8 xt4:16:16 n64:64:64"
P=${P:-3}
for c in $CFGS; do IFS=: read norm w a <<< "$c"
  for m in $MESHES; do IFS=: read mt nx nt <<< "$m"
    run pulse-$norm-$w-a$a-$mt --solution=pulse --norm=$norm --weight=$w --alpha0=$a --C=1.6 --baseNx=4 --baseNt=4 \
        --b=0.5 --nx=$nx --nt=$nt --p=$P --dp=2
  done
  for n in 4 8 16 32; do
    run smooth-$norm-$w-a$a-n$n --solution=smooth --norm=$norm --weight=$w --alpha0=$a --C=1.6 --baseNx=4 --baseNt=4 \
        --b=0.5 --nx=$n --nt=$n --p=$P --dp=2
  done
done
wait
{
  echo "# pulse: norm weight alpha0 | mesh: l2rel (ratio)"
  for c in $CFGS; do IFS=: read norm w a <<< "$c"
    line="$norm $w $a |"
    for m in $MESHES; do IFS=: read mt nx nt <<< "$m"; t=pulse-$norm-$w-a$a-$mt
      line+=" $mt: $(value l2rel $t) ($(value ratio $t))"; done
    echo "$line"
  done
  echo "# smooth: norm weight alpha0 | n: l2err (ratio)"
  for c in $CFGS; do IFS=: read norm w a <<< "$c"
    line="$norm $w $a |"
    for n in 4 8 16 32; do t=smooth-$norm-$w-a$a-n$n; line+=" n=$n: $(value l2err $t) ($(value ratio $t))"; done
    echo "$line"
  done
} | tee "$OUT/summary.txt"
