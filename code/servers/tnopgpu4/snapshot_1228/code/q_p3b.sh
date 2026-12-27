#!/bin/bash
# queue p3b (12-27): 1D1V truth and coarse grids; 4D grids and low-rank runs to time 70 with field histories, states every 2 time units
source /root/tnop/env.sh; cd /root/tnop/code; O=/root/tnop/results/knd_h; L=/root/tnop/logs
run() { tag=$1; shift; [ -e $O/$tag.done ] && return; echo "$(date +%H:%M:%S) start $tag"; "$@" --tag $tag --out $O > $L/h_$tag.log 2>&1 && touch $O/$tag.done; echo "$(date +%H:%M:%S) end $tag"; }
TS="--test twostream --pert obl --alpha 1e-3"
run ts70_d1_N4096 python knd_1d.py --nx 4096 --nv 4096 --steps 1400 --save_every 40
run ts70_d1_N8192 python knd_1d.py --nx 8192 --nv 8192 --steps 1400 --save_every 40
for N in 32 64 128 256; do run ts70_d1_N$N python knd_1d.py --nx $N --nv $N --steps 1400 --save_every 40; done
for N in 32 64 128; do run ts70_d2_spec_N$N python knd_spectral.py --d 2 --N $N $TS --dt 0.05 --steps 1400 --save_every 40 --snap 0 --hist 1; done
for r in 16 32 64; do run ts70_d2_dlra_N64_r$r python knd_dlra.py --d 2 --N 64 --rank $r --nsub 4 $TS --steps 350 --save_every 10 --hist 1; done
run ts70_d2_dlra_N128_r128 python knd_dlra.py --d 2 --N 128 --rank 128 --nsub 4 $TS --steps 350 --save_every 10 --hist 1
run ts70_d2_spec_N128_K16 python knd_spectral.py --d 2 --N 128 $TS --dt 0.05 --steps 1400 --save_every 40 --snap 0 --hist 1 --Kc 16
echo ALLDONE
