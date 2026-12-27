#!/bin/bash
# queue 1: Fourier references and the low-rank sweep to t=50 (4D), then 6D
source /root/tnop/env.sh; cd /root/tnop/code; O=/root/tnop/results/knd_d; L=/root/tnop/logs
run() { tag=$1; shift; [ -e $O/$tag.done ] && return; echo "$(date +%H:%M:%S) start $tag"; "$@" --tag $tag --out $O > $L/$tag.log 2>&1 && touch $O/$tag.done; echo "$(date +%H:%M:%S) end $tag"; }
TS="--test twostream --pert obl --alpha 1e-3"
run ts_obl_d2_spec_N128 python knd_spectral.py --d 2 --N 128 $TS --steps 250
run ts_obl_d2_spec_N64_dt05 python knd_spectral.py --d 2 --N 64 $TS --dt 0.05 --steps 1000 --save_every 200
run ts_obl_d2_spec_N128_dt05 python knd_spectral.py --d 2 --N 128 $TS --dt 0.05 --steps 1000 --save_every 200
for N in 64 128 256; do for r in 16 32 64 128 256; do
  ref=""; [ $N -le 128 ] && ref="--ref ts_obl_d2_spec_N$N"
  run ts_obl_d2_dlra_N${N}_r$r python knd_dlra.py --d 2 --N $N --rank $r --nsub 2 $TS --steps 250 $ref
done; done
for r in 64 128; do run ts_obl_d2_dlra_N128_r${r}_n4 python knd_dlra.py --d 2 --N 128 --rank $r --nsub 4 $TS --steps 250 --ref ts_obl_d2_spec_N128; done
for r in 64 128; do run ts_obl_d2_dlra_N128_r${r}_n1 python knd_dlra.py --d 2 --N 128 --rank $r --nsub 1 $TS --steps 250 --ref ts_obl_d2_spec_N128; done
# 6D
run ts_obl_d3_spec_N32 python knd_spectral.py --d 3 --N 32 $TS --steps 250 --snap_pts 1.2e9
for N in 32 64; do for r in 16 32 64 128; do
  ref=""; [ $N -eq 32 ] && ref="--ref ts_obl_d3_spec_N32"
  run ts_obl_d3_dlra_N${N}_r$r python knd_dlra.py --d 3 --N $N --rank $r --nsub 2 $TS --steps 250 $ref
done; done
for r in 16 32 64; do run ts_obl_d3_dlra_N128_r$r python knd_dlra.py --d 3 --N 128 --rank $r --nsub 2 $TS --steps 250; done
# long runs
for r in 64 128 256; do run ts_obl_d2_dlra_N128_r${r}_long python knd_dlra.py --d 2 --N 128 --rank $r --nsub 2 $TS --steps 750 --save_every 250; done
for r in 128 256; do run ts_obl_d2_dlra_N256_r${r}_long python knd_dlra.py --d 2 --N 256 --rank $r --nsub 2 $TS --steps 750 --save_every 250; done
for cfg in "32 128" "64 64" "64 128" "128 64"; do set -- $cfg; run ts_obl_d3_dlra_N$1_r$2_long python knd_dlra.py --d 3 --N $1 --rank $2 --nsub 2 $TS --steps 500 --save_every 250; done
# Landau damping in 6D
LD="--test landau --pert sum --alpha 0.01"
for N in 32 64 128; do for r in 8 16 32; do run lin_sum_d3_dlra_N${N}_r$r python knd_dlra.py --d 3 --N $N --rank $r --nsub 2 $LD --steps 300; done; done
echo ALLDONE
