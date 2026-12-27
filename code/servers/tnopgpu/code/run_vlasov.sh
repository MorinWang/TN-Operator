#!/bin/bash
# 2D2V Vlasov-Poisson: dense reference at 64^4, tensor train at 64^4, 256^4, 1024^4; GPU 1 only
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2
cd /root/tnop/code; PY=../venv/bin/python
$PY vlasov4d.py --N 64 --state dense --steps 120 --save_every 20 --tag dense_N64 > ../logs/vlasov_dense_N64.out 2>&1
$PY vlasov4d.py --N 64 --state qtt --rank 96 --chi 64 --steps 120 --save_every 20 --ref dense_N64 --tag qtt_N64_c64 > ../logs/vlasov_qtt_N64_c64.out 2>&1
$PY vlasov4d.py --N 1024 --state qtt --rank 96 --chi 64 --steps 120 --save_every 20 --tag qtt_N1024_c64 > ../logs/vlasov_qtt_N1024_c64.out 2>&1
$PY vlasov4d.py --N 256 --state qtt --rank 96 --chi 64 --steps 120 --save_every 20 --tag qtt_N256_c64 > ../logs/vlasov_qtt_N256_c64.out 2>&1
$PY vlasov4d.py --N 64 --state qtt --rank 48 --chi 32 --steps 120 --save_every 20 --ref dense_N64 --tag qtt_N64_c32 > ../logs/vlasov_qtt_N64_c32.out 2>&1
echo VLASOV_DONE
