#!/bin/bash
# sweep variants (sweep-only); args: label "driver options"...
cd /workspace/deps/camellia-build/drivers/papers/RelativisticVlasovSpaceTime
COMMON="--numTimeSlabs=1 --maxSubsteps=1 --separableGraphTestNorm --L2WeightGraph=100 --L2WeightGraphTransportScale=1.6 --L2WeightGraphAccelerationBounds=1.8,0.65 --useSerendipityBasis --useFullTensorTestBasis --solutionOutputFrequency=0 --outputDir=/workspace/deps/runs/sweep --checkMatrixFreeOperator --noMatrixFreeCheckAssembled --noMatrixFreeOneLevel --noMatrixFreeTwoLevel --matrixFreeMultiplicativeSchwarz --matrixFreeSweepOnly --matrixFreeQuadratureEnrichment=0"
while [ $# -gt 1 ]; do
  label=$1; opts=$2; shift 2
  F=/workspace/deps/runs/sweep/c-$label.txt
  timeout 7000 ./PlanarMITLRelativisticSpaceTime $COMMON $opts > $F 2>&1
  echo "== $label: $(grep -E 'dofs \(' $F | head -1 | sed -E 's/;.*//; s/checkMatrixFreeOperator: //')"
  grep -E "beta_k ranges|characteristic faces|transport sweep|sweep without|top eigen|Rayleigh" $F | sed -E 's/ \(lambda in [^)]*\)//'
  grep -E "Throw test|terminate|rror" $F | head -3
done
