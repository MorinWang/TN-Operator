#!/bin/bash
# queue 4: smaller integrator step (four per 0.2) for the runs the text quotes, and a check with eight
source /root/tnop/env.sh; cd /root/tnop/code; O=/root/tnop/results/knd_d; L=/root/tnop/logs
while ! grep -q ALLDONE3 $L/q_dlra1b.log 2>/dev/null; do sleep 30; done
run() { tag=$1; shift; [ -e $O/$tag.done ] && return; echo "$(date +%H:%M:%S) start $tag"; "$@" --tag $tag --out $O > $L/$tag.log 2>&1 && touch $O/$tag.done; echo "$(date +%H:%M:%S) end $tag"; }
TS="--test twostream --pert obl --alpha 1e-3"; LD="--test landau --pert sum --alpha 0.01"
for r in 32 256; do run ts_obl_d2_dlra_N128_r${r}_n4 python knd_dlra.py --d 2 --N 128 --rank $r --nsub 4 $TS --steps 250 --ref ts_obl_d2_spec_N128_dt05 --ref_mult 4; done
for r in 64 128; do run ts_obl_d2_dlra_N128_r${r}_n4e python knd_dlra.py --d 2 --N 128 --rank $r --nsub 4 $TS --steps 250 --ref ts_obl_d2_spec_N128_dt05 --ref_mult 4; done
run ts_obl_d2_dlra_N128_r128_n8 python knd_dlra.py --d 2 --N 128 --rank 128 --nsub 8 $TS --steps 250 --ref ts_obl_d2_spec_N128_dt05 --ref_mult 4
for r in 16 32 64 128; do run ts_obl_d2_dlra_N64_r${r}_n4 python knd_dlra.py --d 2 --N 64 --rank $r --nsub 4 $TS --steps 250 --ref ts_obl_d2_spec_N64_dt05 --ref_mult 4; done
for r in 64 128 256; do run ts_obl_d2_dlra_N256_r${r}_n4 python knd_dlra.py --d 2 --N 256 --rank $r --nsub 4 $TS --steps 250; done
for r in 16 32 64; do run ts_obl_d3_dlra_N32_r${r}_n4 python knd_dlra.py --d 3 --N 32 --rank $r --nsub 4 $TS --steps 250 --ref ts_obl_d3_spec_N32_dt05 --ref_mult 4; done
for r in 16 32 64; do run ts_obl_d3_dlra_N64_r${r}_n4 python knd_dlra.py --d 3 --N 64 --rank $r --nsub 4 $TS --steps 250; done
run ts_obl_d3_dlra_N128_r32_n4 python knd_dlra.py --d 3 --N 128 --rank 32 --nsub 4 $TS --steps 250
for r in 128 256; do run ts_obl_d2_dlra_N128_r${r}_n4_long python knd_dlra.py --d 2 --N 128 --rank $r --nsub 4 $TS --steps 750 --save_every 250; done
run ts_obl_d2_dlra_N256_r256_n4_long python knd_dlra.py --d 2 --N 256 --rank 256 --nsub 4 $TS --steps 750 --save_every 250
run ts_obl_d3_dlra_N64_r64_n4_long python knd_dlra.py --d 3 --N 64 --rank 64 --nsub 4 $TS --steps 500 --save_every 250
run ts_obl_d3_dlra_N64_r128_n4_long python knd_dlra.py --d 3 --N 64 --rank 128 --nsub 4 $TS --steps 500 --save_every 250
for N in 32 64 128; do run lin_sum_d3_dlra_N${N}_r16_n4 python knd_dlra.py --d 3 --N $N --rank 16 --nsub 4 $LD --steps 300; done
echo ALLDONE4
