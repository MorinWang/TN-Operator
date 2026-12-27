#!/bin/bash
# queue p3c (12-27): 6D grid and low-rank runs to time 70 with field histories, states every 2 time units
source /root/tnop/env.sh; cd /root/tnop/code; O=/root/tnop/results/knd_h; L=/root/tnop/logs
run() { tag=$1; shift; [ -e $O/$tag.done ] && return; echo "$(date +%H:%M:%S) start $tag"; "$@" --tag $tag --out $O > $L/h_$tag.log 2>&1 && touch $O/$tag.done; echo "$(date +%H:%M:%S) end $tag"; }
TS="--test twostream --pert obl --alpha 1e-3"
run ts70_d3_spec_N32 python knd_spectral.py --d 3 --N 32 $TS --dt 0.05 --steps 1400 --save_every 40 --snap 0 --hist 1
run ts70_d3_dlra_N32_r64 python knd_dlra.py --d 3 --N 32 --rank 64 --nsub 4 $TS --steps 350 --save_every 10 --hist 1
run ts70_d3_dlra_N64_r64 python knd_dlra.py --d 3 --N 64 --rank 64 --nsub 4 $TS --steps 350 --save_every 10 --hist 1
run ts70_d3_dlra_N64_r128 python knd_dlra.py --d 3 --N 64 --rank 128 --nsub 4 $TS --steps 350 --save_every 10 --hist 1
echo ALLDONE
