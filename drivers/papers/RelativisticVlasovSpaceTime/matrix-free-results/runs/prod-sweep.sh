#!/bin/bash
# production mesh family (L_r), fields on (check after slab 0's solve); args: r p label "extra options"...
cd /workspace/deps/camellia-build/drivers/papers/RelativisticVlasovSpaceTime
PROD="--xElements=8 --tElements=1 --tWidth=1e-1 --gradedVelocityMesh --velocityCoreWidthFactor=2 --velocityCoreHalfWidthFactor=2 --velocityGrowthRatio=3 --dp=2 ${SER---useSerendipityBasis} --numTimeSlabs=${SLABS:-1} --ratio=1.5 --J=5e8 --minSubsteps=${SUB:-2} --maxSubsteps=${SUB:-2} --fixedPointTol=1e-4 --useGraphTestNorm --L2WeightGraph=1e2 --L2WeightGraphTransportScale=${TS:-1.6} --L2WeightGraphAccelerationBounds=${AB:-1.8,0.65}"
MF="--separableGraphTestNorm --useFullTensorTestBasis --solutionOutputFrequency=0 --outputDir=/workspace/deps/runs/prod --checkMatrixFreeOperator --matrixFreeCheckAfterSolve --noMatrixFreeCheckAssembled --noMatrixFreeOneLevel --matrixFreeQuadratureEnrichment=0"
mkdir -p /workspace/deps/runs/prod
r=$1; p=$2; shift 2
while [ $# -gt 1 ]; do
  label=$1; opts=$2; shift 2
  F=/workspace/deps/runs/prod/L$r-p$p-$label.txt
  /usr/bin/time -v timeout ${TO:-7000} ./PlanarMITLRelativisticSpaceTime $PROD $MF --p=$p --numUniformRefinements=$r $opts > $F 2>&1
  echo "== L$r p=$p $label: $(grep -E 'dofs \(' $F | tail -1 | sed -E 's/;.*//; s/checkMatrixFreeOperator: //') | max RSS $(grep "Maximum resident" $F | awk '{print $NF/1e6 " GB"}') | wall $(grep "Elapsed (wall" $F | awk '{print $NF}')"
  grep -E "beta_k ranges|upwind order:|point Jacobi|trace-block Jacobi|transport sweep P|top eigen" $F | sed -E 's/ \(lambda in [^)]*\)//'
  grep -E "two-level" $F | sed -E 's/.*two-level \(//; s/ \(lambda in [^)]*\)//; s/eigenvalue ratio 20, //; s/Galerkin coarse, //; s/setup ([0-9.]+) s:.*/setup \1 s)/'
  grep -E "Throw test|terminate|rror" $F | head -3
done
