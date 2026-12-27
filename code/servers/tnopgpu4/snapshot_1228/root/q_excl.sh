#!/bin/bash
# 12-27: timings with no other job on the card. Waits for the generation of the 4,096 x 4,096 truth (flows 3002, 3003),
# pauses every other python process by PID, runs the equal-cost comparison on four flows and the step times of the tensor trains,
# and resumes the paused processes.
source /root/tnop/env.sh; cd /root/tnop/code; L=/root/tnop/logs; O=/root/tnop/results/knd_t; mkdir -p $O
while kill -0 34468 2>/dev/null; do sleep 30; done
ls /root/tnop/data/decay/N4096_truth/ > $L/excl.txt
PIDS=$(ps -eo pid,comm,args | awk '$2 ~ /^python/ && $0 !~ /jupyter/ {print $1}'); echo "paused: $PIDS  $(date +%H:%M:%S)" >> $L/excl.txt
for p in $PIDS; do kill -STOP $p; done; sleep 5
trap 'for p in $PIDS; do kill -CONT $p 2>/dev/null; done; echo "resumed $(date +%H:%M:%S)" >> $L/excl.txt' EXIT
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader >> $L/excl.txt
NT=$(ls /root/tnop/data/decay/N4096_truth/w_*.npy | wc -l)
python b2d_equalcost.py --truth N4096_truth --max_traj $NT --tag eq_N4096_alone4 > $L/eq_N4096_alone4.log 2>&1; echo "eq4096 done $(date +%H:%M:%S)" >> $L/excl.txt
python b2d_equalcost.py --truth N1024_kp6 --stride 4 --max_traj 4 --tag eq_N1024_alone4 --Nds 64 128 256 512 --Ncs 32 64 128 256 > $L/eq_N1024_alone4.log 2>&1; echo "eq1024 done $(date +%H:%M:%S)" >> $L/excl.txt
TS="--test twostream --pert obl --alpha 1e-3 --state tt --layout pairs --dt 0.2 --mem 1.0 --interp cubic --save_every 1000 --snap 0"
python knd_vlasov.py --d 2 --N 128 $TS --steps 26 --rank 128 --chi 128 --rcond 1e-9 --grow 8 --tag tt_d2_N128_r128_cubic --out $O > $L/timing_tt_d2.log 2>&1; echo "tt4d done $(date +%H:%M:%S)" >> $L/excl.txt
python knd_vlasov.py --d 3 --N 64 $TS --steps 6 --rank 64 --chi 64 --eps 1e-6 --rcond 1e-6 --over 2.0 --grow 64 --tag tt_d3_N64_r64_cubic --out $O > $L/timing_tt_d3.log 2>&1; echo "tt6d done $(date +%H:%M:%S)" >> $L/excl.txt
