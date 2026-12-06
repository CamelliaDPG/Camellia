#!/bin/bash
# core 2: t-only refinements of L0 with the inherited weight (reference grid: 1 time element), exact p = 1 coarse solve
cd /workspace/deps/runs
for tE in 2 4; do ./inherit-run.sh L0-t$tE-inh 0 $tE "--L2WeightGraphInheritFromBaseMesh --L2WeightGraphInheritTimeElements=1 --matrixFreeCoarseDirect"; done
