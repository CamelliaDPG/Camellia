#!/bin/bash
# full tensor-product trial space at L0: p = 2 (both a, in parallel), then p = 4 (both a, one at a time)
cd /workspace/deps/runs
echo 1000 > /proc/self/oom_score_adj
O="--matrixFreeOneLevel --noMatrixFreeTwoLevel --matrixFreeMultiplicativeSchwarz --matrixFreeSweepOnly --matrixFreeWeightedCycleBreaking --matrixFreeMaxSweepBlockCells=0 --matrixFreeMixedFaceTolerance=0"
SER="" AB=1.8,0.65 ./prod-sweep.sh 0 2 ft-a1.8,0.65 "$O" > prod/ft-p2-a1.summary 2>&1 &
SER="" AB=6.11,4.15 ./prod-sweep.sh 0 2 ft-a6.11,4.15 "$O" > prod/ft-p2-a2.summary 2>&1 &
wait
SER="" AB=1.8,0.65 ./prod-sweep.sh 0 4 ft-a1.8,0.65 "$O" > prod/ft-p4-a1.summary 2>&1
SER="" AB=6.11,4.15 ./prod-sweep.sh 0 4 ft-a6.11,4.15 "$O" > prod/ft-p4-a2.summary 2>&1
echo done > prod/ft.done
