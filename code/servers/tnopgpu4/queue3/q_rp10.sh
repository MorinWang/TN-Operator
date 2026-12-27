#!/bin/bash
# queue rp10 (12-27): the six-dimensional tensor-train run with cubic interpolation on an otherwise idle GPU (time per step, field history), after queue rp9
export OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=10 MKL_NUM_THREADS=10; source /root/tnop/env.sh; cd /root/tnop/code; O=/root/tnop/results/knd_h; L=/root/tnop/logs
while pgrep -f "[q]_rp9.sh" > /dev/null; do sleep 20; done
run() { tag=$1; shift; [ -e $O/$tag.done ] && return; echo "$(date +%H:%M:%S) start $tag"; "$@" --tag $tag --out $O > $L/h_$tag.log 2>&1 && touch $O/$tag.done; echo "$(date +%H:%M:%S) end $tag"; }
TS="--test twostream --pert obl --alpha 1e-3"
run ts_obl_d3_pairs_N64_r64_cubic_idle python knd_vlasov.py --d 3 --N 64 $TS --state tt --layout pairs --dt 0.2 --steps 200 --mem 1.0 --hist 1 --rank 64 --chi 64 --rcond 1e-6 --grow 64 --interp cubic --ref refd3N32
echo ALLDONE
