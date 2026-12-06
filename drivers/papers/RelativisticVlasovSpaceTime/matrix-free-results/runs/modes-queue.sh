#!/bin/bash
# two at a time (each run reaches ~6 GB); start the next when fewer than 2 runs are active
cd /workspace/deps/runs
items=("percell|--L2WeightGraph=1e2 --L2WeightGraphTransportScale=1.6 --L2WeightGraphPerCellAccelerationFloor=0.1"
       "ctrl-cathode-fixed4e2|--L2WeightGraph=4e2 --L2WeightGraphTransportScale=0"
       "ctrl-anode-meshscale|--L2WeightGraph=1e2 --L2WeightGraphTransportScale=0 --L2WeightGraphMeshScale=1.6")
for c in "${items[@]}"; do
  while [ $(pgrep -c -x PlanarMITLRelat) -ge 2 ]; do sleep 60; done
  l=${c%%|*}; o=${c#*|}
  echo "$(date +%H:%M) start $l" >> modes/queue.log
  ./coupled-modes.sh "$l" "$o" &
  sleep 300
done
wait
echo "$(date +%H:%M) done" >> modes/queue.log
