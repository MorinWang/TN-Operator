#!/bin/bash
# queue p3r (12-27): planes read along every history of the runs to time 70 (every 2 time units), and density checks
source /root/tnop/env.sh; cd /root/tnop/code; O=/root/tnop/results/knd_h; RP=/root/tnop/results/replay; L=/root/tnop/logs; H=$O/hist
rp() { tag=$1; shift; [ -e $RP/$tag.done ] && return; echo "$(date +%H:%M:%S) $tag"; python knd_replay4.py --tag $tag --out $RP "$@" > $L/$tag.log 2>&1 && touch $RP/$tag.done; }
TT="30 32 34 36 38 40 42 44 46 48 50 52 54 56 58 60 62 64 66 68 70"
for pass in $(seq 1 60); do
  for h in $H/ts70_*_rhoh.npy; do
    t=$(basename $h _rhoh.npy); [ -e $O/$t.done ] || continue
    d=2; [[ $t == *_d3_* ]] && d=3; [[ $t == *_d1_* ]] && d=1; kc=8; [[ $t == *_K16 ]] && kc=16
    rp pl_$t --hist $h --hstep 0.05 --d $d --Kc $kc --mode plane --M 512 --t $TT
    [ $d -eq 1 ] && rp dn_$t --hist $h --hstep 0.05 --d 1 --mode density --N 64 --M 4096 --t 30 40 50 60
    [ $d -eq 2 ] && [[ $t == *spec_N128 || $t == *spec_N32 || $t == *spec_N64 || $t == *dlra_N64_r64 || $t == *spec_N256 ]] && rp dn_$t --hist $h --hstep 0.05 --d 2 --mode density --N 32 --M 384 --t 40 50 60
  done
  [ -e /root/tnop/logs/p3r_stop ] && break
  sleep 120
done
echo ALLDONE
