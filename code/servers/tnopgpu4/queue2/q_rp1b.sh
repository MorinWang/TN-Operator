#!/bin/bash
# queue rp1b (12-27): low-rank histories on 64^4 ahead of queue rp1
source /root/tnop/env.sh; cd /root/tnop/code; O=/root/tnop/results/knd_h; L=/root/tnop/logs; SN=/root/tnop/results/knd_d/snap
run() { tag=$1; shift; [ -e $O/$tag.done ] && return; echo "$(date +%H:%M:%S) start $tag"; "$@" --tag $tag --out $O > $L/h_$tag.log 2>&1 && touch $O/$tag.done; echo "$(date +%H:%M:%S) end $tag"; }
TS="--test twostream --pert obl --alpha 1e-3"
for r in 8 16 32 64 128; do
  run ts_obl_d2_dlra_N64_r${r}_n4 python knd_dlra.py --d 2 --N 64 --rank $r --nsub 4 $TS --steps 250 --hist 1 --ref ts_obl_d2_spec_N64_dt05 --ref_mult 4 --ref_dir $SN
done
echo ALLDONE
