#!/bin/bash
# per-cell acceleration scales at L0, p = 2 (Serendipity), floor fraction $1 of AB = (1.8, 0.65)
cd /workspace/deps/runs
F=$1
AB=1.8,0.65 TO=20000 ./prod-sweep.sh 0 2 percell-f$F "--L2WeightGraphPerCellAccelerationFloor=$F --matrixFreeOneLevel --noMatrixFreeTwoLevel --matrixFreeSmootherVariants=sweep:4:20,sweep:8:120,es:4:20 --matrixFreeWeightedCycleBreaking --matrixFreeCoarseDirect" > prod/percell-f$F.summary 2>&1
grep -E "per-cell acceleration|point Jacobi|trace-block|multigrid variant" prod/L0-p2-percell-f$F.txt >> prod/percell-f$F.summary
echo done >> prod/percell-f$F.summary
