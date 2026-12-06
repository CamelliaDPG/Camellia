#!/bin/bash
# after queues b and c: 8 time cells per slab, inherited then own, one at a time (memory next to the L1 run)
cd /workspace/deps/runs
while pgrep -f "inherit-queue-[bc].sh" > /dev/null; do sleep 60; done
./inherit-run.sh L0-t8-inh 0 8 "--L2WeightGraphInheritFromBaseMesh --L2WeightGraphInheritTimeElements=1 --matrixFreeCoarseDirect"
./inherit-run.sh L0-t8-own 0 8 "--matrixFreeCoarseDirect"
