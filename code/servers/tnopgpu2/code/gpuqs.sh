#!/bin/bash
# usage: gpuq.sh GPU   -- runs the commands appended to /root/tnop/queue/gpu$GPU.txt one at a time, in order
G=$1; S=$2; F=/root/tnop/queue/gpu$G$S.txt; LOG=/root/tnop/logs/gpuq$G$S.log; n=0; touch $F
export CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=3
cd /root/tnop/code
while true; do
  total=$(wc -l < $F)
  if [ $n -lt $total ]; then
    n=$((n+1)); cmd=$(sed -n "${n}p" $F); [ "$cmd" = "STOP" ] && break
    echo "[$(date +%m-%d\ %H:%M)] START $n: $cmd" >> $LOG; bash -c "$cmd"; echo "[$(date +%m-%d\ %H:%M)] END $n rc=$?" >> $LOG
  else sleep 20; fi
done
