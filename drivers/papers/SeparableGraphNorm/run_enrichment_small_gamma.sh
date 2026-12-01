#!/bin/bash
# Paper table "practical vs ideal, small gamma": as run_enrichment.sh, for gamma = alpha h^2/|beta|^2 = 1e-3 .. 1e-8
# (gamma = 1e-8 is an element width h = 1e-4 when alpha and beta are O(1)).  Fixed 8 x 8 mesh, beta = (0.5, 1) on (0,1)^2,
# constant alpha = gamma |beta|^2 / h^2.  As in run_enrichment.sh, the ideal constant is the practical method's with a
# large enrichment (here dp = 10) on the same trial space; for the graph norm the exact mu/(mu+alpha) of the theorem
# (mu = pi^2/4 here; the infimum over all L^2 fields) is reported alongside as a check.
# Second part (layers): gamma = 1e-3 held fixed while the mesh is refined (n = 8, 16, 32; alpha = gamma |beta|^2 n^2), so a
# characteristic crosses more cells at the same element-level gamma.
source "$(dirname "$(realpath "$0")")/common.sh"
GAMMAS="1e-3 1e-4 1e-5 1e-6 1e-7 1e-8"; PS="2 3 4"
GDPS="1 2 3 4 5 6 7 8 9 10"; SDPS="1 2 3 4 10"; LDPS="1 2 3 4 5 6 10"
alpha_for () { awk -v g=$1 -v n=$2 'BEGIN{printf "%.10g", g*1.25*n*n}'; }
for p in $PS; do for g in $GAMMAS; do
  a=$(alpha_for $g 8)
  for dp in $GDPS; do run graph-p$p-g$g-dp$dp --solution=zero --spectrum --norm=graph --weight=const --alpha0=$a --b=0.5 --nx=8 --nt=8 --p=$p --dp=$dp; done
  for dp in $SDPS; do run separable-p$p-g$g-dp$dp --solution=zero --spectrum --norm=separable --weight=const --alpha0=$a --b=0.5 --nx=8 --nt=8 --p=$p --dp=$dp; done
done; done
LAYERS="2:8 2:16 2:32 3:8 3:16"   # p:n
for c in $LAYERS; do IFS=: read p n <<< "$c"; a=$(alpha_for 1e-3 $n)
  for dp in $LDPS; do run layers-p$p-n$n-dp$dp --solution=zero --spectrum --norm=graph --weight=const --alpha0=$a --b=0.5 --nx=$n --nt=$n --p=$p --dp=$dp; done
done
wait
exact () { awk -v a=$1 'BEGIN{mu=(3.14159265358979/2)^2; printf "%.12g", mu/(mu+a)}'; }
ratio () { awk -v l=$1 -v i=$2 'BEGIN{printf "%.4f", l/i}'; }
{
  echo "# small gamma, 8x8: norm p gamma | ideal (dp=10) | graph: ideal / exact mu/(mu+alpha) | ratio at dp = list"
  for norm in graph separable; do for p in $PS; do for g in $GAMMAS; do
    a=$(alpha_for $g 8); ideal=$(value lambda_min $norm-p$p-g$g-dp10)
    if [ $norm = graph ]; then dps=$GDPS; check=$(ratio $ideal $(exact $a)); else dps=$SDPS; check=-; fi
    line="$norm p=$p gamma=$g | $ideal | $check |"
    for dp in $dps; do line+=" $(ratio $(value lambda_min $norm-p$p-g$g-dp$dp) $ideal)"; done
    echo "$line"
  done; done; done
  echo "# layers, gamma = 1e-3 fixed: p n | ideal (dp=10) | ideal / exact | ratio at dp = 1 2 3 4 5 6"
  for c in $LAYERS; do IFS=: read p n <<< "$c"; ideal=$(value lambda_min layers-p$p-n$n-dp10)
    line="p=$p n=$n | $ideal | $(ratio $ideal $(exact $(alpha_for 1e-3 $n))) |"
    for dp in 1 2 3 4 5 6; do line+=" $(ratio $(value lambda_min layers-p$p-n$n-dp$dp) $ideal)"; done
    echo "$line"
  done
} | tee "$OUT/summary.txt"
