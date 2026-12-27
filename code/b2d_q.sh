#!/bin/bash
# usage: b2d_q.sh LANE  -- extra lane of the b2d stream on GPU 2: runs the lines of /root/tnop/queue/b2d_LANE.txt in order
L=$1; F=/root/tnop/queue/b2d_$L.txt; LOG=/root/tnop/logs/b2d/q_$L.log; n=0; touch $F
export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /root/tnop/code
while true; do
  total=$(wc -l < $F)
  if [ $n -lt $total ]; then
    n=$((n+1)); cmd=$(sed -n "${n}p" $F); [ "$cmd" = "STOP" ] && break
    echo "[$(date +%m-%d\ %H:%M)] START $n: $cmd" >> $LOG; bash -c "$cmd"; echo "[$(date +%m-%d\ %H:%M)] END $n rc=$?" >> $LOG
  else sleep 15; fi
done
