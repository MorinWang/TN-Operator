#!/bin/bash
# Final pipeline of the klearn stream on GPU 1 (tnopgpu2): final models, ablations, tensor-train runs, evaluation.
# usage: cd /root/tnop/code && DATAPID=<pid of klearn_data.py> NT=140 NV=20 nohup setsid bash klearn_final.sh > ../logs/klearn_final.out 2>&1 < /dev/null &
# The one-step baselines without learning (tags base, base2) are computed separately by klearn_base.sh and merged in here.
cd /root/tnop/code; export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; PY=../venv/bin/python; L=../logs; RM=../results/klearn/models; NT=${NT:-200}; NV=${NV:-20}
TR=0,1,12,18,24,27,30,39
stamp() { echo "[$(date +%H:%M)] $*"; }
train() { [ -f $RM/$4_M$1_s$5_e2e.pt ] || $PY klearn_train.py --M $1 --feats $2 --hist $3 --name $4_M$1_s$5 --seed $5 --ntraj ${6:-$NT} --nval $NV --iters1 10000 --iters2 1000 > $L/klearn_train_$4_M$1_s$5.out 2>&1; }
tt() { N=$1; m=$2; M=$3; tag=$4; shift 4; [ -f ../results/klearn/tt/${tag}_rho.npy ] || $PY klearn_tt.py --N $N --method $m --M $M --tag $tag "$@" > $L/klearn_tt_$tag.out 2>&1; }
while [ $(ls /root/tnop/data/klearn/train64/*.npz | wc -l) -lt $((NT+NV)) ]; do sleep 30; done
grep -q klearn_data /proc/${DATAPID:-0}/cmdline 2>/dev/null && kill $DATAPID       # stop the training-data generator (own process) once NT+NV trajectories exist
sleep 5; for i in $(seq $((NT+NV)) 260); do rm -f /root/tnop/data/klearn/train64/traj_$(printf %04d $i)*; done
stamp data ready: $(ls /root/tnop/data/klearn/train64/*.npz | wc -l) trajectories
# ---- final models: moments only (the hypothesis) and moments + linear theory, three seeds, M = 5, 10, 20
PIDS=""
for s in 0 1 2; do ( for M in 10 5 20; do train $M mom 0 mom $s; train $M lin 0 lin $s; done ) & PIDS="$PIDS $!"; done
wait $PIDS; stamp final models done
# ---- ablations at M = 10: history input, training-set size
( train 10 mom 1 momh 0 ) & P1=$!; ( train 10 lin 1 linh 0 ) & P2=$!; ( train 10 mom 0 mom-n100 0 100 ) & P3=$!; wait $P1 $P2 $P3; stamp ablations done
for st in sup e2e; do ln -sf mom_M10_s0_$st.pt $RM/mom-n${NT}_M10_s0_$st.pt; done
# ---- one long step from true states on the test set (part A; baselines of klearn_base.sh merged in)
$PY klearn_eval.py --part A --variants "mom:sup,mom:e2e,lin:sup,lin:e2e" --seeds 0,1,2 --only L: --npts 500000 --merge base,base2 --tag final > $L/klearn_evalA_final.out 2>&1
$PY klearn_eval.py --part A --Ms 10 --variants "mom-n25:e2e,mom-n50:e2e,mom-n100:e2e,mom-n${NT}:e2e,lin-n50:e2e,momh:e2e,linh:e2e" --seeds 0 --only L: --npts 500000 --merge base,base2 --tag curve > $L/klearn_evalA_curve.out 2>&1
stamp one-step evaluation done
# ---- tensor-train runs (alone on the GPU: wall times are part of the result)
while pgrep -f "klearn_eval.py" > /dev/null; do sleep 20; done
for N in 64 256 1024; do
  tt $N small 1 N${N}_t0_small_M1_c64
  for M in 10 5 20; do
    [ $N = 256 ] && [ $M != 10 ] && continue
    tt $N learned $M N${N}_t0_learned-lin_M${M}_c64 --ckpt lin_M${M}_s0_e2e; tt $N learned $M N${N}_t0_learned-mom_M${M}_c64 --ckpt mom_M${M}_s0_e2e
    tt $N coarse32i $M N${N}_t0_coarse32i_M${M}_c64; tt $N coarse32l $M N${N}_t0_coarse32l_M${M}_c64
  done
  for m in linear coarse16i frozen oracle; do tt $N $m 10 N${N}_t0_${m}_M10_c64; done
  for t in learned-lin_M10 learned-lin_M5 learned-lin_M20 learned-mom_M10 learned-mom_M5 learned-mom_M20 coarse32i_M10 coarse32i_M5 coarse32i_M20 coarse32l_M10 coarse32l_M5 coarse32l_M20 linear_M10 coarse16i_M10 frozen_M10 oracle_M10; do
    [ -f ../results/klearn/tt/N${N}_t0_${t}_c64_rho.npy ] && $PY klearn_tt.py --compare N${N}_t0_${t}_c64,N${N}_t0_small_M1_c64 > $L/klearn_ttcmp_N${N}_$t.out 2>&1
  done
  stamp tensor-train runs at N=$N done
done
# ---- rollouts (part B) to t = 24 of every method, one process per M; the exact long step ('remap') runs first and its snapshots are kept in results/klearn/remap.
for M in 10 5 20; do
  $PY klearn_eval.py --part B --Ms $M --trajs $TR --variants "mom:e2e,lin:e2e" --seeds 0,1,2 --coarse 16,32 --only remap,oracle,frozen,linear,bigdt,coarse16i,coarse32i,coarse32l,L: --tag finalM$M > $L/klearn_evalB_finalM$M.out 2>&1 &
done
wait
$PY klearn_merge.py
for f in ../results/klearn/tt/N64_t0_*_s120.pt; do t=$(basename $f _s120.pt); $PY klearn_tt.py --post $t > $L/klearn_ttpost_$t.out 2>&1; done
$PY klearn_ref128.py > $L/klearn_ref128_cmp.out 2>&1
stamp ALL DONE
