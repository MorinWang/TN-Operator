#!/bin/bash
# Forced Kolmogorov data on tnopgpu2 GPU 2 (nu=1e-3, kf=4, drag 0.1, spin-up 30, record 30, frames every 0.2)
export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1
cd /root/tnop/data_gen; PY=/root/tnop/venv/bin/python; K=/root/tnop/data/kolmo; L=/root/tnop/logs/b2d; mkdir -p $K $L
gen() { # name N ntraj B seed0
  [ -f $K/$1/meta.json ] && return
  $PY gen_kolmogorov.py $2 1e-3 $3 $4 $5 $K/$1_raw 30 30 0.2 >> $L/gen_kolmo.out 2>&1 || exit 1
}
gen N256_val 256 4 4 6000 && (cd ../code && $PY b2d_prep_kolmo.py $K/N256_val_raw $K/N256_val >> $L/gen_kolmo.out 2>&1)
gen N256_test 256 8 8 7000 && (cd ../code && $PY b2d_prep_kolmo.py $K/N256_test_raw $K/N256_test >> $L/gen_kolmo.out 2>&1)
gen N256_train 256 160 40 5000 && (cd ../code && $PY b2d_prep_kolmo.py $K/N256_train_raw $K/N256_train >> $L/gen_kolmo.out 2>&1)
gen N1024_test 1024 8 8 8000 && (cd ../code && $PY b2d_prep_kolmo.py $K/N1024_test_raw $K/N1024_test --trunc 256 --trunc_out $K/N256_test_t1024 >> $L/gen_kolmo.out 2>&1)
echo KOLMO_DONE >> $L/gen_kolmo.out
