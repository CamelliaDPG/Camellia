#!/bin/bash
# after the running full-tensor p = 2 run (a = 6.11, 4.15): rerun a = (1.8, 0.65) at p = 2; p = 4 only after L1
cd /workspace/deps/runs
echo 1000 > /proc/self/oom_score_adj
O="--matrixFreeOneLevel --noMatrixFreeTwoLevel --matrixFreeMultiplicativeSchwarz --matrixFreeSweepOnly --matrixFreeWeightedCycleBreaking --matrixFreeMaxSweepBlockCells=0 --matrixFreeMixedFaceTolerance=0"
while pgrep -f "prod-sweep.sh 0 2 ft-a6.11" > /dev/null; do sleep 30; done
SER="" AB=1.8,0.65 ./prod-sweep.sh 0 2 ft-a1.8,0.65 "$O" > prod/ft-p2-a1.summary 2>&1
while pgrep -f "l1-variants-detached" > /dev/null; do sleep 60; done
SER="" AB=1.8,0.65 ./prod-sweep.sh 0 4 ft-a1.8,0.65 "$O" > prod/ft-p4-a1.summary 2>&1
SER="" AB=6.11,4.15 ./prod-sweep.sh 0 4 ft-a6.11,4.15 "$O" > prod/ft-p4-a2.summary 2>&1
echo done > prod/ft.done
