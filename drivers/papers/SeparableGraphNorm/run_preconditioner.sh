#!/bin/bash
# Paper section "norm or preconditioner" (question G): the separable Gram matrix G_sep as a preconditioner for the graph
# Gram G_graph on the same test space and weight.  Per cell: kappa(G_sep^-1 G_graph) and PCG iterations for
# G_graph y = r (random r) to a 1e-8 reduction of the preconditioned residual (GramStudy.hpp).
#   2D (SeparableNormTransport2D, beta = (b, 1), 10 x 10 mesh, p = 2, 3, 4, dp = 2):
#     ts: transport-scale weight alpha = C sum_d (s_d/h_d)^2 (alpha_0 = 0), C = 0.1 .. 6.4, b = 0.1, 0.5, 1
#     gamma: constant weight alpha = gamma |beta|^2 / h^2, gamma = 100 .. 1e-8, b = 0.5
#   4D (VlasovManufactured4D, EXE4D; uniform (4,2,4,4) mesh, 8 sampled cells, p = 2, 3, 4, dp = 2): transport-scale weight
#     with alpha_0 = 1e2 and the production acceleration bounds, C = 1.6 and 0.1; and the C = 1.6 weight inherited from the
#     (4,2,4,4) mesh on the once-refined (8,4,8,8) mesh.  p = 4 (2401 test unknowns per cell) takes a few minutes per run.
source "$(dirname "$(realpath "$0")")/common.sh"
EXE4D=${EXE4D:-$(dirname "$EXE")/VlasovManufactured4D}
PS="2 3 4"; CS="0.1 0.4 1.6 6.4"; BS="0.1 0.5 1"; GAMMAS="100 10 1 0.1 0.01 1e-3 1e-4 1e-6 1e-8"
for p in $PS; do
  for b in $BS; do for C in $CS; do
    run ts-p$p-b$b-C$C --solution=zero --gramStudy --gramStudyCells=1 --weight=ts --C=$C --alpha0=0 --b=$b --nx=10 --nt=10 --p=$p --dp=2
  done; done
  for g in $GAMMAS; do
    a=$(awk -v g=$g 'BEGIN{printf "%.10g", g*1.25*100}')
    run gamma-p$p-g$g --solution=zero --gramStudy --gramStudyCells=1 --weight=const --alpha0=$a --b=0.5 --nx=10 --nt=10 --p=$p --dp=2
  done
done
TS4="--alpha=1e2 --accelerationBounds=1.8,0.65 --gramStudy --gramStudyOnly --gramStudyCells=8"
for p in $PS; do
  EXE=$EXE4D run v4d-p$p-C1.6 --nx=4 --nt=2 --nux=4 --nuz=4 --p=$p --dp=2 --alphaTransportScale=1.6 $TS4
  EXE=$EXE4D run v4d-p$p-C0.1 --nx=4 --nt=2 --nux=4 --nuz=4 --p=$p --dp=2 --alphaTransportScale=0.1 $TS4
  EXE=$EXE4D run v4d-p$p-C1.6inh --nx=8 --nt=4 --nux=8 --nuz=8 --p=$p --dp=2 --alphaTransportScale=1.6 --inheritFrom=4,2,4,4 $TS4
done
wait
cell () { echo "$(value kappa_max $1) $(value pcg_max $1)"; }
{
  echo "# ts (2D): p b C | kappa_max pcg_max"
  for p in $PS; do for b in $BS; do for C in $CS; do echo "p=$p b=$b C=$C | $(cell ts-p$p-b$b-C$C)"; done; done; done
  echo "# gamma (2D, b = 0.5): p gamma | kappa_max pcg_max"
  for p in $PS; do for g in $GAMMAS; do echo "p=$p gamma=$g | $(cell gamma-p$p-g$g)"; done; done
  echo "# 4D: p weight | kappa_max pcg_min pcg_max lambda_min lambda_max"
  for p in $PS; do for w in C1.6 C0.1 C1.6inh; do t=v4d-p$p-$w
    echo "p=$p $w | $(value kappa_max $t) $(value pcg_min $t) $(value pcg_max $t) $(value lambda_min $t) $(value lambda_max $t)"
  done; done
} | tee "$OUT/summary.txt"
