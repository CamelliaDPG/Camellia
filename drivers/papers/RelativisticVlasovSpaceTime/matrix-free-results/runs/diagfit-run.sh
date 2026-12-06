#!/bin/bash
# $1: label (a1/a2), $2: acceleration bounds.  Full tensor-product trial space, L0, p = 2: exact diagonal dumped,
# low-rank fits computed while the driver waits, then Jacobi PCG with each fit.
cd /workspace/deps/runs
L=$1; DUMP=/workspace/deps/runs/diagfit/L0-ft-$L.dump
rm -f $DUMP $DUMP.ready
( SER="" AB=$2 TO=20000 ./prod-sweep.sh 0 2 diagfit-$L "--matrixFreeOneLevel --noMatrixFreeTwoLevel --matrixFreeDiagonalFit=$DUMP" > prod/diagfit-$L.summary 2>&1 ) &
until grep -q "waiting for" prod/L0-p2-diagfit-$L.txt 2>/dev/null; do sleep 15; if ! kill -0 $! 2>/dev/null; then echo "driver ended before dump"; exit 1; fi; done
python3 -I /workspace/deps/runs/diagfit/fit_diagonal.py $DUMP /workspace/deps/runs/diagfit/fits-$L > diagfit/fit-$L.log 2>&1
cp /workspace/deps/runs/diagfit/fits-$L/fits.ready-list $DUMP.ready
wait
grep -E "fitted diagonal|Jacobi with|point Jacobi|trace-block" prod/L0-p2-diagfit-$L.txt >> prod/diagfit-$L.summary
echo done >> prod/diagfit-$L.summary
