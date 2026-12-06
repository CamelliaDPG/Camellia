#!/bin/bash
# after the container restart (2026-12-05 ~10:58): L1-own, then L0-t8-own, one at a time
cd /workspace/deps/runs
./inherit-run.sh L1-own 1 1 "--matrixFreeCoarseGMG"
./inherit-run.sh L0-t8-own 0 8 "--matrixFreeCoarseDirect"
