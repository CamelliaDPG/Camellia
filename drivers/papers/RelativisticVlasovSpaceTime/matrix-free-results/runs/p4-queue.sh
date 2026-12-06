#!/bin/bash
# start the L0 p = 4 pair once the p = 3 30-slab pair has finished (two runs at a time)
cd /workspace/deps/runs
until grep -q "^exit" modes/base30/console.log && grep -q "^exit" modes/percell30/console.log; do sleep 120; done
B="--L2WeightGraph=1e2 --L2WeightGraphTransportScale=1.6 --vlasovCellBatchSize=2"
echo "$(date +%H:%M) start p4 pair" >> modes/queue.log
SLABS=25 P=4 ./coupled-modes.sh p4-base "$B" &
SLABS=25 P=4 ./coupled-modes.sh p4-percell "$B --L2WeightGraphPerCellAccelerationFloor=0.1" &
wait
echo "$(date +%H:%M) p4 pair done" >> modes/queue.log
