#!/bin/bash
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2
cd /root/tnop/code; PY=../venv/bin/python
for N in 256 512 2048 8192; do $PY mixing.py --N $N --maps dns --state dense --tag dns_dense_N$N > ../logs/mix_dns_dense_N$N.out 2>&1; done
echo SCAL_DONE
