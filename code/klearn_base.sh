#!/bin/bash
# Methods without learning on the test set (GPU 1), one long step from true states (part A). Rollouts are run by klearn_final.sh.
cd /root/tnop/code; export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; PY=../venv/bin/python; L=../logs
[ -f ../results/klearn/evalA_base.json ] || $PY klearn_eval.py --part A --variants "" --trajs 0-41 --npts 500000 --tag base > $L/klearn_evalA_base.out 2>&1
$PY klearn_eval.py --part A --variants "" --trajs 0-41 --npts 500000 --coarse 16,32 --only coarse16l,coarse32l --tag base2 > $L/klearn_evalA_base2.out 2>&1
