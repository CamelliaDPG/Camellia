#!/bin/bash
# one large run at a time (15 GB): L1-inh was OOM-killed next to L0-t8-inh, and L1-own was stopped to save t8-inh
cd /workspace/deps/runs
while kill -0 1915 2>/dev/null; do sleep 30; done
grep -q '^exit' inherit/L0-t8-inh.txt || echo "exit (queue d stopped; see Exit status above)" >> inherit/L0-t8-inh.txt
mv inherit/L1-inh.txt inherit/L1-inh-oomkilled.txt; mv inherit/L1-own.txt inherit/L1-own-stopped.txt
./inherit-run.sh L1-inh 1 1 "--L2WeightGraphInheritFromBaseMesh --matrixFreeCoarseGMG"
./inherit-run.sh L0-t8-own 0 8 "--matrixFreeCoarseDirect"
./inherit-run.sh L1-own 1 1 "--matrixFreeCoarseGMG"
