#!/bin/bash
# inherited-weight sweep test (2026-12-04): one run; args: label r tElements "extra options"
# p = 2, a = (6.11, 4.15), one substep, separable norm, Serendipity trial, full tensor test, fields on after slab 0's solve
cd /workspace/deps/camellia-build/drivers/papers/RelativisticVlasovSpaceTime
label=$1; r=$2; tE=$3; extra=$4
PROD="--xElements=8 --tElements=$tE --tWidth=1e-1 --gradedVelocityMesh --velocityCoreWidthFactor=2 --velocityCoreHalfWidthFactor=2 --velocityGrowthRatio=3 --dp=2 --useSerendipityBasis --numTimeSlabs=1 --ratio=1.5 --J=5e8 --minSubsteps=1 --maxSubsteps=1 --fixedPointTol=1e-4 --useGraphTestNorm --L2WeightGraph=1e2 --L2WeightGraphTransportScale=1.6 --L2WeightGraphAccelerationBounds=6.11,4.15"
MF="--separableGraphTestNorm --useFullTensorTestBasis --solutionOutputFrequency=0 --outputDir=/workspace/deps/runs/inherit/out-$label --checkMatrixFreeOperator --matrixFreeCheckAfterSolve --noMatrixFreeCheckAssembled --matrixFreeQuadratureEnrichment=0 --noMatrixFreeTwoLevel --matrixFreeOneLevel --matrixFreeSmootherVariants=sweep:4:20,sweep:8:120,es:4:20 --matrixFreeWeightedCycleBreaking"
mkdir -p /workspace/deps/runs/inherit/out-$label
F=/workspace/deps/runs/inherit/$label.txt
OMP_NUM_THREADS=1 /usr/bin/time -v ./PlanarMITLRelativisticSpaceTime $PROD $MF --p=2 --numUniformRefinements=$r $extra > $F 2>&1
echo "exit $?" >> $F
