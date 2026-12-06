#!/bin/bash
cd /workspace/deps/camellia-build/drivers/papers/RelativisticVlasovSpaceTime
COMMON="--numTimeSlabs=1 --maxSubsteps=1 --separableGraphTestNorm --L2WeightGraph=100 --L2WeightGraphTransportScale=1.6 --L2WeightGraphAccelerationBounds=1.8,0.65 --useSerendipityBasis --useFullTensorTestBasis --solutionOutputFrequency=0 --checkMatrixFreeOperator --matrixFreeCheckBeforeSolve --noMatrixFreeCheckAssembled --noMatrixFreeOneLevel --matrixFreeQuadratureEnrichment=0 --outputDir=/workspace/deps/runs/mfcheck --p=2 --tElements=1"
OUT=/workspace/deps/runs/lanczos-sweep.txt
: > $OUT
for n in 4 8; do for d in 2 3 4; do
  timeout 3000 ./PlanarMITLRelativisticSpaceTime $COMMON --xElements=$n --vElements=$n --matrixFreeChebyshevDegree=$d > /workspace/deps/runs/mfcheck/sweep2-$n-$d.txt 2>&1
  echo "n=$n $(grep -E "two-level" /workspace/deps/runs/mfcheck/sweep2-$n-$d.txt | sed -E 's/ \(setup.*//')" >> $OUT
done; done
echo done >> $OUT
