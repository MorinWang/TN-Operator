#!/bin/bash
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2
cd /root/tnop/code; PY=../venv/bin/python
$PY mixing.py --N 4096 --maps dns --state dense --tag dns_dense_N4096
$PY mixing.py --N 1024 --maps dns --state dense --tag dns_dense_N1024
while [ ! -f /root/tnop/results/lag_Nc64_K4.pt ]; do sleep 20; done
$PY evaluate.py --tag v1 --models lag=lag_Nc64_K4 lag0 persist --tests N256_test N512_test N1024_test
$PY mixing.py --N 4096 --maps lag --state dense --tag lag_dense_N4096
$PY mixing.py --N 1024 --maps lag --state dense --tag lag_dense_N1024
$PY mixing.py --N 4096 --maps lag0 --state dense --tag lag0_dense_N4096
$PY mixing.py --N 4096 --maps lag --state qtt --rank 128 --tag lag_qtt_N4096_r128
$PY mixing.py --N 16384 --maps lag --state qtt --rank 160 --tag lag_qtt_N16384_r160
$PY mixing.py --N 65536 --maps lag --state qtt --rank 192 --tag lag_qtt_N65536_r192
echo MIX_QUEUE_DONE
