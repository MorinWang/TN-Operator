#!/bin/bash
# Rollouts (part B) of the methods without learning, one process per M, including the exact long step ('remap') whose snapshots are kept in
# results/klearn/remap. klearn_final.sh later adds the learned operators to the same trajectories and merges these results (tags base0M<M>).
cd /root/tnop/code; export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; PY=../venv/bin/python; L=../logs; TR=0,1,12,18,24,27,30,39
for M in 10 5 20; do
  $PY klearn_eval.py --part B --Ms $M --trajs $TR --variants "" --coarse 16,32 --only remap,oracle,frozen,linear,bigdt,coarse16i,coarse32i,coarse32l --tag base0M$M > $L/klearn_evalB_base0M$M.out 2>&1 &
done
wait
