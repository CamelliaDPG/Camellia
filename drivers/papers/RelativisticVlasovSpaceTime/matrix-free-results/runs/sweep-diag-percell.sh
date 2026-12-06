#!/bin/bash
# L0, p = 2: (1) the sweep alone with its top eigenvector, per-cell a_u(K) and box-wide a = (6.11, 4.15);
# (2) multigrid with the sweep smoother, Chebyshev interval bottom near the sweep's lambda_min, per-cell a_u(K)
cd /workspace/deps/runs
D="--noMatrixFreeTwoLevel --matrixFreeMultiplicativeSchwarz --matrixFreeSweepOnly --matrixFreeWeightedCycleBreaking --matrixFreeSweepDiagnose --matrixFreeSweepDiagnoseVariant=0 --matrixFreeMaxSweepBlockCells=0 --matrixFreeMixedFaceTolerance=0"
case $1 in
  diag-percell) AB=1.8,0.65 ./prod-sweep.sh 0 2 sdiag-percell "$D --L2WeightGraphPerCellAccelerationFloor=0.1" > prod/sdiag-percell.summary 2>&1 ;;
  diag-a2)      AB=6.11,4.15 ./prod-sweep.sh 0 2 sdiag-a2 "$D" > prod/sdiag-a2.summary 2>&1 ;;
  interval)     AB=1.8,0.65 ./prod-sweep.sh 0 2 interval-percell "--L2WeightGraphPerCellAccelerationFloor=0.1 --noMatrixFreeTwoLevel --matrixFreeSmootherVariants=sweep:4:46,sweep:6:46,sweep:6:115,sweep:4:20 --matrixFreeSlowModeDiagnose --matrixFreeWeightedCycleBreaking --matrixFreeCoarseDirect" > prod/interval-percell.summary 2>&1 ;;
esac
echo done >> prod/$( [ $1 = interval ] && echo interval-percell || echo s$1 ).summary
