#!/bin/bash
# L1 production mesh, fields on (one production substep), a = (6.11, 4.15): sweep and element-Schwarz smoothers over the full GMG hierarchy
while pgrep -f "prod-sweep.sh 0" > /dev/null; do sleep 30; done
cd /workspace/deps/runs
SUB=1 TO=40000 AB=6.11,4.15 ./prod-sweep.sh 1 2 both "--matrixFreeSweepSmoother --matrixFreeCompareSmoothers --matrixFreeWeightedCycleBreaking --matrixFreeChebyshevDegree=4 --matrixFreeCoarseGMG" > /workspace/deps/runs/prod/L1-both.summary 2>&1
grep -E "two-level" /workspace/deps/runs/prod/L1-p2-both.txt >> /workspace/deps/runs/prod/L1-both.summary
echo done >> /workspace/deps/runs/prod/L1-both.summary
