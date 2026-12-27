#!/bin/bash
# queue rp7 (12-27): pictures at 2,048 x 2,048 points, distance between field histories, modes and time steps of the history (4D first)
source /root/tnop/env.sh; cd /root/tnop/code; O=/root/tnop/results/knd_h; RP=/root/tnop/results/replay; L=/root/tnop/logs; H=$O/hist
rp() { tag=$1; shift; [ -e $RP/$tag.done ] && return; echo "$(date +%H:%M:%S) $tag"; python knd_replay2.py --tag $tag --out $RP "$@" > $L/$tag.log 2>&1 && touch $RP/$tag.done; }
hs() { t=$1; s=0.2; [[ $t == *dt05* || $t == *_n4* ]] && s=0.05; [[ $t == *dt025* ]] && s=0.025; echo $s; }
for pass in $(seq 1 40); do
  R4=ts_obl_d2_spec_N128_dt05
  if [ -e $O/$R4.done ]; then
    rp pic_d2_N128 --hist $H/${R4}_rhoh.npy --hstep 0.05 --d 2 --mode plane --M 2048 --t 30 40 50
    [ -e $O/ts_obl_d2_spec_N32_dt05.done ] && rp pic_d2_N32 --hist $H/ts_obl_d2_spec_N32_dt05_rhoh.npy --hstep 0.05 --d 2 --mode plane --M 2048 --t 30 40 50
    rp pic_d2_N128_zoom --hist $H/${R4}_rhoh.npy --hstep 0.05 --d 2 --mode plane --M 2048 --t 40 50 --win 11.0 20.4 -1.6 1.6
    for t in ts_obl_d2_spec_N32_dt05 ts_obl_d2_spec_N64_dt05 ts_obl_d2_spec_N64_dt025 ts_obl_d2_dlra_N64_r8_n4 ts_obl_d2_dlra_N64_r16_n4 ts_obl_d2_dlra_N64_r32_n4 ts_obl_d2_dlra_N64_r64_n4 ts_obl_d2_dlra_N64_r128_n4 \
             ts_obl_d2_dlra_N128_r32_n4 ts_obl_d2_dlra_N128_r64_n4 ts_obl_d2_dlra_N128_r128_n4 ts_obl_d2_dlra_N128_r256_n4 ts_obl_d2_pairs_N128_r64 ts_obl_d2_pairs_N128_r128_cubic ts_obl_d2_pairs_N128_r64_cubic; do
      [ -e $O/$t.done ] && rp dp_$t --hist $H/${R4}_rhoh.npy --hstep 0.05 --hist2 $H/${t}_rhoh.npy --hstep2 $(hs $t) --d 2 --mode disp --M 256 --t 10 20 30 40 50
    done
    for m in 1 2 3 4; do rp mm_d2_N128_m$m --hist $H/${R4}_rhoh.npy --hstep 0.05 --d 2 --mode plane --M 512 --t 30 40 50 --mmax $m; done
    for ts in 2 4; do rp ts_d2_N128_s$ts --hist $H/${R4}_rhoh.npy --hstep 0.05 --d 2 --mode plane --M 512 --t 30 40 50 --tsub $ts; done
  fi
  R6=ts_obl_d3_dlra_N64_r128_n4
  if [ -e $O/$R6.done ]; then
    for t in ts_obl_d3_spec_N32_dt05 ts_obl_d3_dlra_N32_r16_n4 ts_obl_d3_dlra_N32_r32_n4 ts_obl_d3_dlra_N32_r64_n4 ts_obl_d3_dlra_N64_r32_n4 ts_obl_d3_dlra_N64_r64_n4; do
      [ -e $O/$t.done ] && rp dp_$t --hist $H/${R6}_rhoh.npy --hstep 0.05 --hist2 $H/${t}_rhoh.npy --hstep2 $(hs $t) --d 3 --mode disp --M 256 --t 10 20 30 40 50
    done
    for m in 1 2 4; do rp mm_d3_r128_m$m --hist $H/${R6}_rhoh.npy --hstep 0.05 --d 3 --mode plane --M 512 --t 30 40 --mmax $m; done
    rp pic_d3_r128 --hist $H/${R6}_rhoh.npy --hstep 0.05 --d 3 --mode plane --M 1024 --t 40
  fi
  [ -e $O/ts_obl_d3_spec_N32_dt05.done ] && rp pic_d3_N32b --hist $H/ts_obl_d3_spec_N32_dt05_rhoh.npy --hstep 0.05 --d 3 --mode plane --M 1024 --t 40
  sleep 120
done
echo ALLDONE
