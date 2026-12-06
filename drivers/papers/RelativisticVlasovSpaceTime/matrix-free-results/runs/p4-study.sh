#!/bin/bash
# p = 4: matrix-free hierarchy vs production GMG, base 2x1x2x2, uniform refinements $1
r=$1
cd /workspace/deps/camellia-build/drivers/papers/RelativisticVlasovSpaceTime
COMMON="--numTimeSlabs=1 --maxSubsteps=1 --separableGraphTestNorm --L2WeightGraph=100 --L2WeightGraphTransportScale=1.6 --L2WeightGraphAccelerationBounds=1.8,0.65 --useSerendipityBasis --useFullTensorTestBasis --solutionOutputFrequency=0 --outputDir=/workspace/deps/runs/mfcheck --p=4 --xElements=2 --vElements=2 --tElements=1 --numUniformRefinements=$r"
MF="--checkMatrixFreeOperator --matrixFreeCheckBeforeSolve --noMatrixFreeCheckAssembled --noMatrixFreeOneLevel --matrixFreeQuadratureEnrichment=0 --matrixFreeChebyshevDegree=4 --matrixFreeCoarseGMG"
OUT=/workspace/deps/runs/p4-study-$r.txt
: > $OUT
for sm in "--matrixFreeElementSchwarzSmoother" "--matrixFreeDiagonalSmoother"; do
  F=/workspace/deps/runs/mfcheck/p4-$r$sm.txt
  /usr/bin/time -v timeout 7000 ./PlanarMITLRelativisticSpaceTime $COMMON $MF $sm > $F 2>&1
  echo "r=$r MF $sm: $(grep -E "dofs \(" $F | sed -E 's/;.*//; s/checkMatrixFreeOperator: //') | $(grep -E "two-level" $F | sed -E 's/.*\): //') | max RSS $(grep "Maximum resident" $F | awk '{print $NF/1e6 " GB"}') | wall $(grep "Elapsed (wall" $F | awk '{print $NF}')" >> $OUT
  grep -E "Throw test|terminate" $F | head -2 >> $OUT
done
F=/workspace/deps/runs/mfcheck/p4prod-$r.txt
/usr/bin/time -v timeout 7000 ./PlanarMITLRelativisticSpaceTime $COMMON --maxDofsForDirectSolve=100 --timeMonitorSummary > $F 2>&1
echo "r=$r production GMG: $(grep -E "numVlasovDofs" $F | head -1 | sed 's/;.*//') | $(grep -E "^Iter" $F | tail -1 | awk '{print $2}') iterations | $(grep -E "^Belos: PseudoBlockCGSolMgr total solve time|^BF::localStiffnessMatrixAndRHS|^Solution::populateStiffnessAndLoad" $F | sed -E 's/  +/ /g' | tr '\n' ';') | max RSS $(grep "Maximum resident" $F | awk '{print $NF/1e6 " GB"}') | wall $(grep "Elapsed (wall" $F | awk '{print $NF}')" >> $OUT
echo done >> $OUT
