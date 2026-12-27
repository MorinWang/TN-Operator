#!/bin/bash
# one training job at a time, to keep host memory low; GPU 1 only
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1
cd /root/tnop/code; PY=../venv/bin/python; K=/root/tnop/data/kolmo
$PY train.py --model lag --name kolmo_lag_Nc64_K4 --train $K/N256_train --val $K/N256_val --stride 1 --epochs 40 --log_every 4 > ../logs/train_kolmo_lag_Nc64_K4.out 2>&1
$PY evaluate.py --tag v2 --models lag=lag_Nc64_K4 coarse64 coarse128 --tests N256_test N512_test N1024_test N2048_test > ../logs/eval_v2.out 2>&1
$PY evaluate.py --tag kolmo --root /root/tnop/data/kolmo --stride 1 --max_traj 1 --models lag=kolmo_lag_Nc64_K4 coarse32 coarse64 coarse128 lag0 persist --tests N256_test N1024_test > ../logs/eval_kolmo.out 2>&1
$PY train.py --model lag --name kolmo_lag_Nc32_K4 --Nc 32 --train $K/N256_train --val $K/N256_val --stride 1 --epochs 40 --log_every 4 > ../logs/train_kolmo_lag_Nc32_K4.out 2>&1
$PY train.py --model fno --name fno_w32_m24 --width 32 --modes 24 --epochs 40 --log_every 2 > ../logs/train_fno_w32_m24.out 2>&1
$PY evaluate.py --tag fno --models fno=fno_w32_m24 --tests N256_test N512_test N1024_test N2048_test > ../logs/eval_fno.out 2>&1
echo TRAIN_QUEUE_DONE
