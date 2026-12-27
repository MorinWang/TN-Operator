#!/bin/bash
# decaying-turbulence family; GPU 1 only
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1
cd /root/tnop/data_gen; PY=../venv/bin/python; D=/root/tnop/data/decay; C="--dt_save 0.25 --nframes 33"
$PY gen_decay.py --N 256  --ntraj 96 --B 32 --seed0 0    --out $D/N256_train $C
$PY gen_decay.py --N 256  --ntraj 8  --B 8  --seed0 1000 --out $D/N256_val $C
$PY gen_decay.py --N 256  --ntraj 8  --B 8  --seed0 2000 --out $D/N256_test $C --maps
$PY gen_decay.py --N 512  --ntraj 8  --B 4  --seed0 2000 --out $D/N512_test $C --maps
$PY gen_decay.py --N 1024 --ntraj 4  --B 2  --seed0 2000 --out $D/N1024_test $C --maps
$PY gen_decay.py --N 1024 --ntraj 4  --B 4  --seed0 2004 --out $D/N1024_test $C
$PY gen_decay.py --N 2048 --ntraj 4  --B 2  --seed0 2000 --out $D/N2048_test $C
$PY gen_decay.py --N 4096 --ntraj 2  --B 1  --seed0 2000 --out $D/N4096_test $C
echo QUEUE_DONE
