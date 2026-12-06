#!/bin/bash
# per-cell a_u(K) times $1 on cells where a_u changes sign; neighborhood $2; L0, p = 2
cd /workspace/deps/runs
F=$1; N=$2; L=ms$F-n$N
AB=1.8,0.65 TO=20000 ./prod-sweep.sh 0 2 $L "--L2WeightGraphPerCellAccelerationFloor=0.1 --L2WeightGraphPerCellAccelerationNeighborhood=$N --L2WeightGraphPerCellAccelerationMixedSignFactor=$F --matrixFreeOneLevel --noMatrixFreeTwoLevel --matrixFreeMultiplicativeSchwarz --matrixFreeSweepOnly --matrixFreeWeightedCycleBreaking --matrixFreeSweepDiagnose --matrixFreeSweepDiagnoseVariant=0 --matrixFreeMaxSweepBlockCells=0 --matrixFreeMixedFaceTolerance=0 --matrixFreeSmootherVariants=sweep:4:20,sweep:6:46,sweep:8:120,es:4:20 --matrixFreeCoarseDirect" > prod/$L.summary 2>&1
echo done >> prod/$L.summary
