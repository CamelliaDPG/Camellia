#!/bin/bash
# Paper table "phase-space experiments": exact relative L^2 error of f on the 4D manufactured problem, base mesh
# (nx, nt, nux, nuz) = (4, 2, 4, 4) and its bisection in each single direction, per test norm and weight:
#   graph with constant alpha; graph / separable with the transport-scale weight (alpha_0 = 1e2, C, production
#   acceleration bounds 1.8, 0.65); the same with the weight inherited from the base mesh (--inheritFrom=4,2,4,4).
# p = 2, dp = 2.  EXE: path to VlasovManufactured4D.  About 20 s (base) to 3 min (refined) per serial run.
source "$(dirname "$(realpath "$0")")/common.sh"
MESHES="base:4:2:4:4 x:8:2:4:4 t:4:4:4:4 ux:4:2:8:4 uz:4:2:4:8"
CFGS=${CFGS:-"grapha1 grapha1e2 grapha1e4 graphC0.1 graphC1.6 sepC0.1 sepC1.6 graphC1.6inh sepC1.6inh"}
args_for () {
  case $1 in
    grapha*)    echo "--alpha=${1#grapha}" ;;
    graphC*inh) local C=${1#graphC}; echo "--alpha=1e2 --alphaTransportScale=${C%inh} --accelerationBounds=1.8,0.65 --inheritFrom=4,2,4,4" ;;
    sepC*inh)   local C=${1#sepC};   echo "--alpha=1e2 --alphaTransportScale=${C%inh} --accelerationBounds=1.8,0.65 --inheritFrom=4,2,4,4 --separableTestNorm" ;;
    graphC*)    echo "--alpha=1e2 --alphaTransportScale=${1#graphC} --accelerationBounds=1.8,0.65" ;;
    sepC*)      echo "--alpha=1e2 --alphaTransportScale=${1#sepC} --accelerationBounds=1.8,0.65 --separableTestNorm" ;;
  esac
}
for cfg in $CFGS; do
  for m in $MESHES; do IFS=: read mt nx nt nux nuz <<< "$m"
    run $cfg-$mt --p=2 --dp=2 --nx=$nx --nt=$nt --nux=$nux --nuz=$nuz $(args_for $cfg)
  done
done
wait
{
  echo "# cfg | relative exact L2 error of f: base x t ux uz"
  for cfg in $CFGS; do
    line="$cfg |"
    for m in $MESHES; do line+=" ${m%%:*}=$(value relative_exact_l2_error $cfg-${m%%:*})"; done
    echo "$line"
  done
} | tee "$OUT/summary.txt"
