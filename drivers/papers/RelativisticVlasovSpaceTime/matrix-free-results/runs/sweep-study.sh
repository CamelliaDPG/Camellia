#!/bin/bash
# one-level element Schwarz: additive vs symmetric multiplicative (cell-ID, random, upwind order); $1 = p, $2.. = refinements
p=$1; shift
cd /workspace/deps/camellia-build/drivers/papers/RelativisticVlasovSpaceTime
COMMON="--numTimeSlabs=1 --maxSubsteps=1 --separableGraphTestNorm --L2WeightGraph=100 --L2WeightGraphTransportScale=1.6 --L2WeightGraphAccelerationBounds=1.8,0.65 --useSerendipityBasis --useFullTensorTestBasis --solutionOutputFrequency=0 --outputDir=/workspace/deps/runs/sweep --p=$p --xElements=2 --vElements=2 --tElements=1"
MF="--checkMatrixFreeOperator --matrixFreeCheckBeforeSolve --noMatrixFreeCheckAssembled --noMatrixFreeOneLevel --noMatrixFreeTwoLevel --matrixFreeMultiplicativeSchwarz --matrixFreeQuadratureEnrichment=0"
for r in "$@"; do
  F=/workspace/deps/runs/sweep/p$p-r$r.txt
  /usr/bin/time -v timeout 7000 ./PlanarMITLRelativisticSpaceTime $COMMON $MF --numUniformRefinements=$r > $F 2>&1
  echo "== p=$p r=$r: $(grep -E "dofs \(" $F | sed -E 's/;.*//; s/checkMatrixFreeOperator: //') | max RSS $(grep "Maximum resident" $F | awk '{print $NF/1e6 " GB"}') | wall $(grep "Elapsed (wall" $F | awk '{print $NF}')"
  grep -A4 "element Schwarz, one level" $F
  grep -E "Throw test|terminate|rror" $F | head -3
done
