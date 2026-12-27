#!/bin/bash
# 12-27: step time of the 4D tensor train at its full bond dimension with no other job on the card. After q_excl.sh
# has ended, every python process except the running tensor-train job (PID 33348, at step ~210 of 250) is paused until that job ends.
L=/root/tnop/logs
while kill -0 34760 2>/dev/null; do sleep 5; done
sleep 3
PIDS=$(ps -eo pid,comm,args | awk '$2 ~ /^python/ && $0 !~ /jupyter/ && $1 != 33348 {print $1}'); echo "excl2 paused: $PIDS  $(date +%H:%M:%S) step $(grep -c step $L/h_ts_obl_d2_pairs_N128_r128_cubic_norenorm.log)" >> $L/excl.txt
for p in $PIDS; do kill -STOP $p; done
trap 'for p in $PIDS; do kill -CONT $p 2>/dev/null; done; echo "excl2 resumed $(date +%H:%M:%S)" >> $L/excl.txt' EXIT
while kill -0 33348 2>/dev/null; do sleep 5; done
