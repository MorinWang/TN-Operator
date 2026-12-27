#!/bin/bash
# queue rp9 (12-27): conservation of the tensor-train pull-back without the renormalisation of the mass
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8; source /root/tnop/env.sh; cd /root/tnop/code; O=/root/tnop/results/knd_h; L=/root/tnop/logs
run() { tag=$1; shift; [ -e $O/$tag.done ] && return; echo "$(date +%H:%M:%S) start $tag"; "$@" --tag $tag --out $O > $L/h_$tag.log 2>&1 && touch $O/$tag.done; echo "$(date +%H:%M:%S) end $tag"; }
TS="--test twostream --pert obl --alpha 1e-3"; TT="--state tt --layout pairs --dt 0.2 --steps 250 --mem 1.0 --renorm 0"
run ts_obl_d2_pairs_N128_r64_norenorm python knd_vlasov.py --d 2 --N 128 $TS $TT --rank 64 --chi 64 --rcond 1e-9 --grow 8
run ts_obl_d2_pairs_N128_r128_cubic_norenorm python knd_vlasov.py --d 2 --N 128 $TS $TT --rank 128 --chi 128 --rcond 1e-9 --grow 8 --interp cubic
echo ALLDONE
