#!/bin/bash
# after the L1 run: production L0, fields on, a = (6.11, 4.15): Jacobi and sweep kappa
while pgrep -f l1-detached.sh > /dev/null; do sleep 60; done
cd /workspace/deps/runs
O="--matrixFreeOneLevel --noMatrixFreeTwoLevel --matrixFreeMultiplicativeSchwarz --matrixFreeSweepOnly --matrixFreeWeightedCycleBreaking --matrixFreeMaxSweepBlockCells=0 --matrixFreeMixedFaceTolerance=0"
AB=6.11,4.15 ./prod-sweep.sh 0 2 jac-ab "$O" > /workspace/deps/runs/prod/L0-jac-ab.summary 2>&1
echo done >> /workspace/deps/runs/prod/L0-jac-ab.summary
