#!/bin/bash
# after the L0 diagonal-fit runs: L1, p = 2, one substep: per-cell acceleration scales (Jacobi + multigrid variants),
# then the box-wide a = (6.11, 4.15) Jacobi baseline (its multigrid numbers are in L1-p2-variants.txt)
cd /workspace/deps/runs
while pgrep -f "diagfit-run.sh" > /dev/null; do sleep 60; done
SUB=1 TO=60000 AB=1.8,0.65 ./prod-sweep.sh 1 2 percell "--L2WeightGraphPerCellAccelerationFloor=0.1 --matrixFreeOneLevel --noMatrixFreeTwoLevel --matrixFreeSmootherVariants=sweep:4:20,sweep:8:120,es:4:20 --matrixFreeWeightedCycleBreaking --matrixFreeCoarseGMG" > prod/L1-percell.summary 2>&1
grep -E "per-cell acceleration|point Jacobi|trace-block|multigrid variant" prod/L1-p2-percell.txt >> prod/L1-percell.summary
echo done >> prod/L1-percell.summary
SUB=1 TO=60000 AB=6.11,4.15 ./prod-sweep.sh 1 2 jacobi-a2 "--matrixFreeOneLevel --noMatrixFreeTwoLevel" > prod/L1-jacobi-a2.summary 2>&1
grep -E "point Jacobi|trace-block" prod/L1-p2-jacobi-a2.txt >> prod/L1-jacobi-a2.summary
echo done >> prod/L1-jacobi-a2.summary
