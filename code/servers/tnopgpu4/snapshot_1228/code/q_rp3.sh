#!/bin/bash
# queue rp3 (12-27): tensor-train runs with their field history saved
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6; source /root/tnop/env.sh; cd /root/tnop/code; O=/root/tnop/results/knd_h; RP=/root/tnop/results/replay; L=/root/tnop/logs; SN=/root/tnop/results/knd_d/snap; mkdir -p $O/snap $RP
run() { tag=$1; shift; [ -e $O/$tag.done ] && return; echo "$(date +%H:%M:%S) start $tag"; "$@" --tag $tag --out $O > $L/h_$tag.log 2>&1 && touch $O/$tag.done; echo "$(date +%H:%M:%S) end $tag"; }
rp() { tag=$1; shift; [ -e $RP/$tag.done ] && return; echo "$(date +%H:%M:%S) start $tag"; python knd_replay.py --tag $tag --out $RP "$@" > $L/$tag.log 2>&1 && touch $RP/$tag.done; echo "$(date +%H:%M:%S) end $tag"; }
TS="--test twostream --pert obl --alpha 1e-3"
for s in 50 100 150 200 250; do ln -sf $SN/ts_obl_d2_spec_N128_dt05_s$((s*4)).npy $O/snap/refd2N128_s$s.npy; ln -sf $SN/ts_obl_d3_spec_N32_dt05_s$((s*4)).npy $O/snap/refd3N32_s$s.npy; done
TT="--state tt --layout pairs --dt 0.2 --steps 250 --mem 1.0 --hist 1"
G64="--d 2 --mode grid --N 64 --ref ts_obl_d2_spec_N64_dt05 --ref_dir $SN --t 20 30 40 50"
run ts_obl_d2_pairs_N128_r64 python knd_vlasov.py --d 2 --N 128 $TS $TT --rank 64 --chi 64 --rcond 1e-9 --grow 8 --ref refd2N128
rp rp_d2_tt_N128_r64_lin_g64 --hist $O/hist/ts_obl_d2_pairs_N128_r64_rhoh.npy --hstep 0.2 $G64
run ts_obl_d2_pairs_N128_r128_cubic python knd_vlasov.py --d 2 --N 128 $TS $TT --rank 128 --chi 128 --rcond 1e-9 --grow 8 --interp cubic --ref refd2N128
rp rp_d2_tt_N128_r128_cub_g64 --hist $O/hist/ts_obl_d2_pairs_N128_r128_cubic_rhoh.npy --hstep 0.2 $G64
run ts_obl_d2_pairs_N128_r64_cubic python knd_vlasov.py --d 2 --N 128 $TS $TT --rank 64 --chi 64 --rcond 1e-9 --grow 8 --interp cubic --ref refd2N128
rp rp_d2_tt_N128_r64_cub_g64 --hist $O/hist/ts_obl_d2_pairs_N128_r64_cubic_rhoh.npy --hstep 0.2 $G64
run ts_obl_d3_pairs_N64_r64_cubic python knd_vlasov.py --d 3 --N 64 $TS $TT --rank 64 --chi 64 --rcond 1e-6 --grow 64 --interp cubic --ref refd3N32
rp rp_d3_tt_N64_r64_cub_s32 --hist $O/hist/ts_obl_d3_pairs_N64_r64_cubic_rhoh.npy --hstep 0.2 --d 3 --mode sample --N 32 --P 1000000 --ref ts_obl_d3_spec_N32_dt05 --ref_dir $SN --t 20 30 40 50
echo ALLDONE
