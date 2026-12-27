#!/bin/bash
# equal-cost comparison with no other job on the GPU: every other python process is paused by PID for its duration and resumed afterwards
source /root/tnop/env.sh; cd /root/tnop/code; L=/root/tnop/logs
B=$(ps -eo pid,cmd | grep "[b]ash q_2d.sh" | awk '{print $1}' | tail -1); P=$(ps -eo pid,cmd | grep "[b]2d_equalcost.py --truth N4096_truth --tag eq_N4096 " | awk '{print $1}' | head -1)
[ -n "$B" ] && kill $B; [ -n "$P" ] && kill $P; sleep 2
PIDS=$(ps -eo pid,comm,cmd | awk '$2 ~ /^python/ && $0 !~ /jupyter/ {print $1}'); echo "paused: $PIDS" > $L/eq_alone.txt
for p in $PIDS; do kill -STOP $p; done; sleep 3
nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader >> $L/eq_alone.txt
python b2d_equalcost.py --truth N1024_kp6 --stride 4 --tag eq_N1024_alone --Nds 64 128 256 512 --Ncs 32 64 128 256 > $L/eq_N1024_alone.log 2>&1
python b2d_equalcost.py --truth N4096_truth --tag eq_N4096_alone > $L/eq_N4096_alone.log 2>&1
for p in $PIDS; do kill -CONT $p; done; echo "resumed $(date +%H:%M:%S)" >> $L/eq_alone.txt
