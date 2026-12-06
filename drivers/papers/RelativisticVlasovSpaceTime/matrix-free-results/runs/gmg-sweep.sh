#!/bin/bash
# matrix-free GMG (full h-hierarchy below) with the transport sweep or element Schwarz in the Chebyshev smoother; args: label "options"...
cd /workspace/deps/camellia-build/drivers/papers/RelativisticVlasovSpaceTime
COMMON="--numTimeSlabs=1 --maxSubsteps=1 --separableGraphTestNorm --L2WeightGraph=100 --L2WeightGraphTransportScale=1.6 --L2WeightGraphAccelerationBounds=1.8,0.65 --useSerendipityBasis --useFullTensorTestBasis --solutionOutputFrequency=0 --outputDir=/workspace/deps/runs/sweep --checkMatrixFreeOperator --matrixFreeCheckBeforeSolve --noMatrixFreeCheckAssembled --noMatrixFreeOneLevel --matrixFreeQuadratureEnrichment=0 $COARSE"
while [ $# -gt 1 ]; do
  label=$1; opts=$2; shift 2
  F=/workspace/deps/runs/sweep/gmg-$label.txt
  timeout 7000 ./PlanarMITLRelativisticSpaceTime $COMMON $opts > $F 2>&1
  echo "== $label: $(grep -E 'dofs \(' $F | head -1 | sed -E 's/;.*//; s/checkMatrixFreeOperator: //')"
  grep -E "two-level" $F | sed -E 's/.*two-level \(//; s/ \(lambda in [^)]*\)//; s/eigenvalue ratio 20, //; s/Galerkin coarse, //'
  grep -E "Throw test|terminate|rror" $F | head -3
done
