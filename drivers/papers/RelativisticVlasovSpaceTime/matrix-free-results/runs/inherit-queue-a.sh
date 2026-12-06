#!/bin/bash
# core 0: the L1 pair (GMG coarse hierarchy)
cd /workspace/deps/runs
./inherit-run.sh L1-inh 1 1 "--L2WeightGraphInheritFromBaseMesh --matrixFreeCoarseGMG"
./inherit-run.sh L1-own 1 1 "--matrixFreeCoarseGMG"
