#!/bin/bash
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2
cd /root/tnop/code; PY=../venv/bin/python
$PY test_transport.py 1024 64 12 1      > ../logs/stab_r64.out 2>&1
$PY test_transport.py 1024 96 12 1 64   > ../logs/stab_r96_chi64.out 2>&1
$PY test_transport.py 1024 128 12 1 96  > ../logs/stab_r128_chi96.out 2>&1
$PY test_transport.py 1024 96 12 2 64   > ../logs/stab_r96_chi64_sw2.out 2>&1
echo STAB_DONE
