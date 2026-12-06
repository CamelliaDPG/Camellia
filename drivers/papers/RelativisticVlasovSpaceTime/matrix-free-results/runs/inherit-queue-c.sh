#!/bin/bash
# core 3: the same with the per-cell (own-cell) weight
cd /workspace/deps/runs
for tE in 2 4; do ./inherit-run.sh L0-t$tE-own 0 $tE "--matrixFreeCoarseDirect"; done
