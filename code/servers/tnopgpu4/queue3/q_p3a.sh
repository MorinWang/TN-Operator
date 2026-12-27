#!/bin/bash
# queue p3a (12-27): Fourier grid on 256^4 points to time 70 with its field history (bound on the reference)
source /root/tnop/env.sh; cd /root/tnop/code; O=/root/tnop/results/knd_h; L=/root/tnop/logs
run() { tag=$1; shift; [ -e $O/$tag.done ] && return; echo "$(date +%H:%M:%S) start $tag"; "$@" --tag $tag --out $O > $L/h_$tag.log 2>&1 && touch $O/$tag.done; echo "$(date +%H:%M:%S) end $tag"; }
TS="--test twostream --pert obl --alpha 1e-3"
run ts70_d2_spec_N256 python knd_spectral.py --d 2 --N 256 $TS --dt 0.05 --steps 1400 --save_every 40 --snap 0 --hist 1
echo ALLDONE
