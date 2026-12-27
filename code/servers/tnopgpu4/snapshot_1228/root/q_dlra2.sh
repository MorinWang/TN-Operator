#!/bin/bash
# queue 2 (after queue 1): errors against Fourier grids with a quarter of the time step
source /root/tnop/env.sh; cd /root/tnop/code; O=/root/tnop/results/knd_d; L=/root/tnop/logs
while ! grep -q ALLDONE $L/q_dlra1.log; do sleep 30; done
run() { tag=$1; shift; [ -e $O/$tag.done ] && return; echo "$(date +%H:%M:%S) start $tag"; "$@" --tag $tag --out $O > $L/$tag.log 2>&1 && touch $O/$tag.done; echo "$(date +%H:%M:%S) end $tag"; }
TS="--test twostream --pert obl --alpha 1e-3"
for N in 64 128; do for r in 16 32 64 128 256; do
  run ts_obl_d2_dlra_N${N}_r${r}_e python knd_dlra.py --d 2 --N $N --rank $r --nsub 2 $TS --steps 250 --ref ts_obl_d2_spec_N${N}_dt05 --ref_mult 4
done; done
run ts_obl_d3_spec_N32_dt05 python knd_spectral.py --d 3 --N 32 $TS --dt 0.05 --steps 1000 --save_every 200 --snap_pts 1.2e9
for r in 16 32 64 128; do run ts_obl_d3_dlra_N32_r${r}_e python knd_dlra.py --d 3 --N 32 --rank $r --nsub 2 $TS --steps 250 --ref ts_obl_d3_spec_N32_dt05 --ref_mult 4; done
echo ALLDONE2
