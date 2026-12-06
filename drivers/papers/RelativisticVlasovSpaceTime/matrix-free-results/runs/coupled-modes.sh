#!/bin/bash
# Coupled cathode/anode mode tests: L0 production base mesh (8 graded x, 1 t per slab, 11x10 graded velocity),
# p=3, dp=2, Serendipity, SCL emission, transport-scale graph norm, 20 slabs; one rank per case.
# usage: coupled-modes.sh label "extra options"   (output in /workspace/deps/runs/modes/label)
cd /workspace/deps/camellia-build/drivers/papers/RelativisticVlasovSpaceTime
label=$1; extra=$2
OUT=/workspace/deps/runs/modes/$label
mkdir -p $OUT; rm -f $OUT/phase_reductions*.csv
BASE="--gradedVelocityMesh --velocityCoreWidthFactor=2 --velocityCoreHalfWidthFactor=2 --velocityGrowthRatio=3 \
 --xElements=8 --tElements=1 --numUniformRefinements=${L:-0} --maxDofsForDirectSolve=0 --p=${P:-3} --dp=2 \
 --tWidth=1e-1 --numTimeSlabs=${SLABS:-20} --ratio=1.5 --minSubsteps=2 --maxSubsteps=10 --fixedPointTol=1e-4 --J=5e8 \
 --useSerendipityBasis --accuracyDiagnostics --densityDiagnostic --phaseSpaceDiagnostic \
 --useGraphTestNorm --L2WeightGraphAccelerationBounds=1.8,0.65 --solutionOutputFrequency=0 --timingLog"
OMP_NUM_THREADS=1 /usr/bin/time -v mpirun --allow-run-as-root --bind-to none -np ${NP:-1} ./PlanarMITLRelativisticSpaceTime $BASE $extra --outputDir=$OUT > $OUT/console.log 2>&1
echo "exit $?" >> $OUT/console.log
