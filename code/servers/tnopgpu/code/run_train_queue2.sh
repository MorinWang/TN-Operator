#!/bin/bash
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1
cd /root/tnop/code; PY=../venv/bin/python; K=/root/tnop/data/kolmo
# more forced-turbulence training data, generated directly at 256^2 (resolved at nu=1e-3)
( cd ../data_gen && $PY gen_kolmogorov.py 256 1e-3 40 20 5000 $K/N256_big_raw 30 30 0.2 > ../logs/gen_kolmo256.out 2>&1 && $PY - <<PY
import glob, json, os, shutil
d = "/root/tnop/data/kolmo/N256_big"; os.makedirs(d, exist_ok=True)
for i, f in enumerate(sorted(glob.glob("/root/tnop/data/kolmo/N256_big_raw/traj_*.npy"))): shutil.move(f, f"{d}/w_{i:05d}.npy")
json.dump(dict(nu=1e-3, dt_save=0.2, nframes=151, N=256, forcing=dict(kf=4, alpha=0.1)), open(f"{d}/meta.json", "w"))
PY
) &
while [ ! -f /root/tnop/results/kolmo_lag_Nc64_K4.pt ]; do sleep 15; done
$PY evaluate.py --tag v2 --models lag=lag_Nc64_K4 coarse64 coarse128 --tests N256_test N512_test N1024_test N2048_test > ../logs/eval_v2.out 2>&1
$PY evaluate.py --tag kolmo --root $K --stride 1 --max_traj 1 --models lag=kolmo_lag_Nc64_K4 coarse32 coarse64 coarse128 lag0 persist --tests N256_test N1024_test > ../logs/eval_kolmo.out 2>&1
wait
$PY train.py --model lag --name kolmo_big_lag_Nc64_K4 --train $K/N256_big --val $K/N256_val --stride 1 --epochs 16 --log_every 2 > ../logs/train_kolmo_big_lag_Nc64_K4.out 2>&1
$PY evaluate.py --tag kolmo_big --root $K --stride 1 --max_traj 1 --models lag=kolmo_big_lag_Nc64_K4 --tests N256_test N1024_test > ../logs/eval_kolmo_big.out 2>&1
$PY train.py --model fno --name fno_w32_m24 --width 32 --modes 24 --epochs 40 --log_every 2 > ../logs/train_fno_w32_m24.out 2>&1
$PY evaluate.py --tag fno --models fno=fno_w32_m24 --tests N256_test N512_test N1024_test N2048_test > ../logs/eval_fno.out 2>&1
echo TRAIN_QUEUE2_DONE
