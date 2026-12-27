#!/bin/bash
# tensor-train dye runs with the stable recipe: cross interpolation at rank r, then rounding to chi
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2
cd /root/tnop/code; PY=../venv/bin/python
$PY mixing.py --N 4096 --maps lag --state qtt --rank 192 --chi 128 --tag lag_qtt_N4096_c128
$PY mixing.py --N 1024 --maps lag --state qtt --rank 144 --chi 96 --tag lag_qtt_N1024_c96
$PY mixing.py --N 1024 --maps lag --state qtt --rank 96 --chi 64 --tag lag_qtt_N1024_c64
$PY mixing.py --N 1024 --maps lag --state qtt --rank 48 --chi 32 --tag lag_qtt_N1024_c32
$PY analyze_mix.py
$PY mixing.py --N 16384 --maps lag --state qtt --rank 192 --chi 128 --steps 8 --tag lag_qtt_N16384_c128
echo MIX_QUEUE2_DONE
