#!/bin/bash
# queue rp2 (12-27): 6D histories (Fourier grid, low-rank), the distribution read along them; low-rank on 128^4
source /root/tnop/env.sh; cd /root/tnop/code; O=/root/tnop/results/knd_h; RP=/root/tnop/results/replay; L=/root/tnop/logs; SN=/root/tnop/results/knd_d/snap; mkdir -p $O $RP
run() { tag=$1; shift; [ -e $O/$tag.done ] && return; echo "$(date +%H:%M:%S) start $tag"; "$@" --tag $tag --out $O > $L/h_$tag.log 2>&1 && touch $O/$tag.done; echo "$(date +%H:%M:%S) end $tag"; }
rp() { tag=$1; shift; [ -e $RP/$tag.done ] && return; echo "$(date +%H:%M:%S) start $tag"; python knd_replay.py --tag $tag --out $RP "$@" > $L/$tag.log 2>&1 && touch $RP/$tag.done; echo "$(date +%H:%M:%S) end $tag"; }
TS="--test twostream --pert obl --alpha 1e-3"
ls -la $SN | grep d3
run ts_obl_d3_spec_N32_dt05 python knd_spectral.py --d 3 --N 32 $TS --dt 0.05 --steps 1000 --save_every 200 --snap 0 --hist 1
S6="--d 3 --mode sample --N 32 --P 1000000 --ref ts_obl_d3_spec_N32_dt05 --ref_dir $SN --t 20 30 40 50"
rp rp_d3_spec_N32_s32 --hist $O/hist/ts_obl_d3_spec_N32_dt05_rhoh.npy --hstep 0.05 $S6
for r in 16 32 64; do
  run ts_obl_d3_dlra_N32_r${r}_n4 python knd_dlra.py --d 3 --N 32 --rank $r --nsub 4 $TS --steps 250 --hist 1 --ref ts_obl_d3_spec_N32_dt05 --ref_mult 4 --ref_dir $SN
  rp rp_d3_dlra_N32_r${r}_s32 --hist $O/hist/ts_obl_d3_dlra_N32_r${r}_n4_rhoh.npy --hstep 0.05 $S6
done
for r in 32 64 128; do
  run ts_obl_d3_dlra_N64_r${r}_n4 python knd_dlra.py --d 3 --N 64 --rank $r --nsub 4 $TS --steps 250 --hist 1
  rp rp_d3_dlra_N64_r${r}_s32 --hist $O/hist/ts_obl_d3_dlra_N64_r${r}_n4_rhoh.npy --hstep 0.05 $S6
done
G64="--d 2 --mode grid --N 64 --ref ts_obl_d2_spec_N64_dt05 --ref_dir $SN --t 20 30 40 50"
for r in 32 64 128 256; do
  run ts_obl_d2_dlra_N128_r${r}_n4 python knd_dlra.py --d 2 --N 128 --rank $r --nsub 4 $TS --steps 250 --hist 1 --ref ts_obl_d2_spec_N128_dt05 --ref_mult 4 --ref_dir $SN
  rp rp_d2_dlra_N128_r${r}_g64 --hist $O/hist/ts_obl_d2_dlra_N128_r${r}_n4_rhoh.npy --hstep 0.05 $G64
done
echo ALLDONE
