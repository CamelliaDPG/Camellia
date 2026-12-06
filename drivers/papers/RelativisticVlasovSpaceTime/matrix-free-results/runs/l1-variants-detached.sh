#!/bin/bash
cd /workspace/deps/runs
SUB=1 TO=60000 AB=6.11,4.15 ./prod-sweep.sh 1 2 variants "--noMatrixFreeTwoLevel --matrixFreeSmootherVariants=sweep:4:20,sweep:4:120,sweep:8:120 --matrixFreeSlowModeDiagnose --matrixFreeWeightedCycleBreaking --matrixFreeCoarseGMG" > prod/L1-variants.summary 2>&1
grep -E "multigrid variant|slowest error|dof class" prod/L1-p2-variants.txt >> prod/L1-variants.summary
echo done >> prod/L1-variants.summary
