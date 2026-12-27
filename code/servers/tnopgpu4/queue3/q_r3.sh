#!/bin/bash
# 12-27: (1) composed maps again, with the unresolved velocity of a step defined as in the one-step test and saved at every frame;
# (2) the low-rank run of rank 128 on 64^6 points to time 70, as the single six-dimensional reference, and the planes read along its history.
source /root/tnop/env.sh; cd /root/tnop/code; O=/root/tnop/results/knd_h; RP=/root/tnop/results/replay; L=/root/tnop/logs; H=$O/hist
echo "$(date +%H:%M:%S) rollmap2"; python b2d_rollmap.py --tests N256_kp6 N1024_kp6 N1024_kp24 N1024_s53 --tag rollmap2 > $L/rollmap2.log 2>&1
echo "$(date +%H:%M:%S) dlra r128"; rm -f $O/ts70_d3_dlra_N64_r128.done
python knd_dlra.py --d 3 --N 64 --rank 128 --nsub 4 --test twostream --pert obl --alpha 1e-3 --steps 350 --save_every 10 --hist 1 --tag ts70_d3_dlra_N64_r128 --out $O > $L/h_ts70_d3_dlra_N64_r128.log 2>&1 && touch $O/ts70_d3_dlra_N64_r128.done
echo "$(date +%H:%M:%S) read r128"; python knd_replay4.py --tag pl_ts70_d3_dlra_N64_r128 --out $RP --hist $H/ts70_d3_dlra_N64_r128_rhoh.npy --hstep 0.05 --d 3 --Kc 8 --mode plane --M 512 --t 30 32 34 36 38 40 42 44 46 48 50 52 54 56 58 60 62 64 66 68 70 > $L/pl_ts70_d3_dlra_N64_r128.log 2>&1
echo "$(date +%H:%M:%S) ALLDONE"
