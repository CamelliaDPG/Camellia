#!/bin/bash
# Paper table "practical vs ideal": lambda_min at test enrichment dp, divided by lambda_min at dp = 6 (ideal),
# constant weight alpha = gamma |beta|^2 / h^2, beta = (0.5, 1), 8 x 8 mesh (h = 1/8), p = 2, 3, 4.
source "$(dirname "$(realpath "$0")")/common.sh"
GAMMAS="0.01 0.1 1 10 100"; DPS="1 2 3 4 6"; PS="2 3 4"
for norm in graph separable; do for p in $PS; do for g in $GAMMAS; do
  a=$(awk -v g=$g 'BEGIN{printf "%.10g", g*1.25*64}')
  for dp in $DPS; do
    run $norm-p$p-g$g-dp$dp --solution=zero --spectrum --norm=$norm --weight=const --alpha0=$a --b=0.5 --nx=8 --nt=8 --p=$p --dp=$dp
  done
done; done; done
wait
{
  echo "# norm p gamma | ideal lambda_min (dp=6) | ratio at dp = 1 2 3 4"
  for norm in graph separable; do for p in $PS; do for g in $GAMMAS; do
    ideal=$(value lambda_min $norm-p$p-g$g-dp6)
    line="$norm p=$p gamma=$g | $ideal |"
    for dp in 1 2 3 4; do line+=" $(awk -v l=$(value lambda_min $norm-p$p-g$g-dp$dp) -v i=$ideal 'BEGIN{printf "%.3f", l/i}')"; done
    echo "$line"
  done; done; done
} | tee "$OUT/summary.txt"
