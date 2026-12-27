#!/bin/bash
# queue rp5 (12-27): the (x1, v1) plane read along every stored field history, 512 x 512 points, t = 10..50
source /root/tnop/env.sh; cd /root/tnop/code; O=/root/tnop/results/knd_h; RP=/root/tnop/results/replay; L=/root/tnop/logs
for pass in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24; do
  for h in $O/hist/ts_obl_d[23]_*_rhoh.npy; do
    t=$(basename $h _rhoh.npy); [ -e $O/$t.done ] || continue; [ -e $RP/pl_$t.done ] && continue
    d=2; [[ $t == *_d3_* ]] && d=3
    hs=0.2; [[ $t == *dt05* || $t == *_n4* ]] && hs=0.05; [[ $t == *dt025* ]] && hs=0.025
    echo "$(date +%H:%M:%S) plane $t d=$d h=$hs"
    python knd_replay.py --tag pl_$t --out $RP --hist $h --hstep $hs --d $d --mode plane --M 512 --t 10 20 30 40 50 > $L/pl_$t.log 2>&1 && touch $RP/pl_$t.done
  done
  sleep 240
done
echo ALLDONE
