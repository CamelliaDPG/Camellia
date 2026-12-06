#!/bin/bash
# L1-own moved ahead of L0-t8-own (2026-12-05); t8-own after queue e
cd /workspace/deps/runs
while pgrep -f inherit-queue-e.sh > /dev/null; do sleep 60; done
./inherit-run.sh L0-t8-own 0 8 "--matrixFreeCoarseDirect"
