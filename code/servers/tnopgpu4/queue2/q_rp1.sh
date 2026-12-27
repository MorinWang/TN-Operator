#!/bin/bash
# queue rp1 (12-27): field histories of grid and low-rank runs, and the distribution read along them
source /root/tnop/env.sh; cd /root/tnop/code; O=/root/tnop/results/knd_h; RP=/root/tnop/results/replay; L=/root/tnop/logs; mkdir -p $O $RP
run() { tag=$1; shift; [ -e $O/$tag.done ] && return; echo "$(date +%H:%M:%S) start $tag"; "$@" --tag $tag --out $O > $L/h_$tag.log 2>&1 && touch $O/$tag.done; echo "$(date +%H:%M:%S) end $tag"; }
rp() { tag=$1; shift; [ -e $RP/$tag.done ] && return; echo "$(date +%H:%M:%S) start $tag"; python knd_replay.py --tag $tag --out $RP "$@" > $L/$tag.log 2>&1 && touch $RP/$tag.done; echo "$(date +%H:%M:%S) end $tag"; }
TS="--test twostream --pert obl --alpha 1e-3"
# 1D validation: a grid that resolves the distribution
run ts_d1_spec_N2048 python knd_spectral.py --d 1 --N 2048 $TS --dt 0.05 --steps 1000 --save_every 200 --hist 1
rp rp_d1_val --hist $O/hist/ts_d1_spec_N2048_rhoh.npy --hstep 0.05 --d 1 --mode grid --N 2048 --ref ts_d1_spec_N2048 --ref_dir $O/snap --t 10 20 30 40 50
# 4D: Fourier grids
for N in 32 64 128; do run ts_obl_d2_spec_N${N}_dt05 python knd_spectral.py --d 2 --N $N $TS --dt 0.05 --steps 1000 --save_every 200 --hist 1; done
run ts_obl_d2_spec_N64_dt025 python knd_spectral.py --d 2 --N 64 $TS --dt 0.025 --steps 2000 --save_every 400 --hist 1 --snap 0
G64="--d 2 --mode grid --N 64 --ref ts_obl_d2_spec_N64_dt05 --ref_dir $O/snap --t 20 30 40 50"
for N in 32 64 128; do rp rp_d2_spec_N${N}_g64 --hist $O/hist/ts_obl_d2_spec_N${N}_dt05_rhoh.npy --hstep 0.05 $G64; done
rp rp_d2_spec_N64_dt025_g64 --hist $O/hist/ts_obl_d2_spec_N64_dt025_rhoh.npy --hstep 0.025 $G64
# 4D: low-rank solver, 64^4
for r in 8 16 32 64 128; do
  run ts_obl_d2_dlra_N64_r${r}_n4 python knd_dlra.py --d 2 --N 64 --rank $r --nsub 4 $TS --steps 250 --hist 1 --ref ts_obl_d2_spec_N64_dt05 --ref_mult 4 --ref_dir $O/snap
  rp rp_d2_dlra_N64_r${r}_g64 --hist $O/hist/ts_obl_d2_dlra_N64_r${r}_n4_rhoh.npy --hstep 0.05 $G64
done
echo ALLDONE
