#!/bin/bash
# which direction's refinement drives the growth: base meshes x t v (v: both u directions), no uniform refinement; $1 = p
p=$1; shift
cd /workspace/deps/camellia-build/drivers/papers/RelativisticVlasovSpaceTime
COMMON="--numTimeSlabs=1 --maxSubsteps=1 --separableGraphTestNorm --L2WeightGraph=100 --L2WeightGraphTransportScale=1.6 --L2WeightGraphAccelerationBounds=1.8,0.65 --useSerendipityBasis --useFullTensorTestBasis --solutionOutputFrequency=0 --outputDir=/workspace/deps/runs/sweep --p=$p"
MF="--checkMatrixFreeOperator --matrixFreeCheckBeforeSolve --noMatrixFreeCheckAssembled --noMatrixFreeOneLevel --noMatrixFreeTwoLevel --matrixFreeMultiplicativeSchwarz --matrixFreeQuadratureEnrichment=0 $EXTRA"
for mesh in "$@"; do
  read x t v <<< "$(echo $mesh | tr 'x' ' ')"
  F=/workspace/deps/runs/sweep/aniso-p$p-$mesh.txt
  timeout 7000 ./PlanarMITLRelativisticSpaceTime $COMMON $MF --xElements=$x --tElements=$t --vElements=$v > $F 2>&1
  echo "== p=$p mesh x,t,v = $x,$t,$v: $(grep -E "dofs \(" $F | sed -E 's/;.*//; s/checkMatrixFreeOperator: //')"
  grep -E "element blocks, additive|element blocks, multiplicative, upwind|owner blocks, multiplicative, upwind|transport sweep|cycle breaks" $F | sed -E 's/ \(lambda in [^)]*\)//'
  grep -E "Throw test|terminate|rror" $F | head -3
done
