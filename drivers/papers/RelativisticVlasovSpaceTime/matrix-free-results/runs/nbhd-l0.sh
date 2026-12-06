#!/bin/bash
# per-cell a_u(K) from the cell and its face neighbors ($1: 1 velocity faces, 2 all faces), L0, p = 2: Jacobi, the sweep
# alone with its top eigenvector, and multigrid variants
cd /workspace/deps/runs
N=$1
AB=1.8,0.65 TO=20000 ./prod-sweep.sh 0 2 nbhd$N "--L2WeightGraphPerCellAccelerationFloor=0.1 --L2WeightGraphPerCellAccelerationNeighborhood=$N --matrixFreeOneLevel --noMatrixFreeTwoLevel --matrixFreeMultiplicativeSchwarz --matrixFreeSweepOnly --matrixFreeWeightedCycleBreaking --matrixFreeSweepDiagnose --matrixFreeSweepDiagnoseVariant=0 --matrixFreeMaxSweepBlockCells=0 --matrixFreeMixedFaceTolerance=0 --matrixFreeSmootherVariants=sweep:4:20,sweep:6:46,sweep:8:120,es:4:20 --matrixFreeCoarseDirect" > prod/nbhd$N.summary 2>&1
echo done >> prod/nbhd$N.summary
