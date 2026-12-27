#!/bin/bash
# queue rp8 (12-27): distance between field histories with quantiles (4D against the 128^4 Fourier grid, 6D against the low-rank solver of rank 128 on 64^6)
source /root/tnop/env.sh; cd /root/tnop/code; O=/root/tnop/results/knd_h; RP=/root/tnop/results/replay; L=/root/tnop/logs; H=$O/hist
rp() { tag=$1; shift; [ -e $RP/$tag.done ] && return; echo "$(date +%H:%M:%S) $tag"; python knd_replay3.py --tag $tag --out $RP "$@" > $L/$tag.log 2>&1 && touch $RP/$tag.done; }
hs() { t=$1; s=0.2; [[ $t == *dt05* || $t == *_n4* ]] && s=0.05; [[ $t == *dt025* ]] && s=0.025; echo $s; }
for pass in $(seq 1 30); do
  R4=ts_obl_d2_spec_N128_dt05
  for t in ts_obl_d2_spec_N32_dt05 ts_obl_d2_spec_N64_dt05 ts_obl_d2_spec_N64_dt025 ts_obl_d2_dlra_N64_r8_n4 ts_obl_d2_dlra_N64_r16_n4 ts_obl_d2_dlra_N64_r32_n4 ts_obl_d2_dlra_N64_r64_n4 ts_obl_d2_dlra_N64_r128_n4 \
           ts_obl_d2_dlra_N128_r32_n4 ts_obl_d2_dlra_N128_r64_n4 ts_obl_d2_dlra_N128_r128_n4 ts_obl_d2_dlra_N128_r256_n4 ts_obl_d2_pairs_N128_r64 ts_obl_d2_pairs_N128_r128_cubic ts_obl_d2_pairs_N128_r64_cubic; do
    [ -e $O/$t.done ] && rp dq_$t --hist $H/${R4}_rhoh.npy --hstep 0.05 --hist2 $H/${t}_rhoh.npy --hstep2 $(hs $t) --d 2 --mode disp --M 256 --t 20 30 35 40 45 50
  done
  R6=ts_obl_d3_dlra_N64_r128_n4
  if [ -e $O/$R6.done ]; then
    for t in ts_obl_d3_spec_N32_dt05 ts_obl_d3_dlra_N32_r16_n4 ts_obl_d3_dlra_N32_r32_n4 ts_obl_d3_dlra_N32_r64_n4 ts_obl_d3_dlra_N64_r32_n4 ts_obl_d3_dlra_N64_r64_n4; do
      [ -e $O/$t.done ] && rp dq_$t --hist $H/${R6}_rhoh.npy --hstep 0.05 --hist2 $H/${t}_rhoh.npy --hstep2 $(hs $t) --d 3 --mode disp --M 128 --t 30 40 50
    done
  fi
  sleep 150
done
echo ALLDONE
