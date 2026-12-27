#!/bin/bash
# queue 2d (12-27): two-dimensional measurements
source /root/tnop/env.sh; cd /root/tnop/code; D=/root/tnop/data/decay; L=/root/tnop/logs
st() { echo "$(date +%H:%M:%S) $*"; }
# data: fine simulations with maps for three energy-containing scales, a long 256^2 run with maps, a 4096^2 truth
for kp in 6 12 24; do [ -e $D/N1024_kp$kp/meta.json ] || { st gen N1024_kp$kp; python gen_decay.py --N 1024 --ntraj 4 --B 4 --seed0 3000 --out $D/N1024_kp$kp --maps --dt_save 0.125 --nframes 65 --kp $kp > $L/gen_N1024_kp$kp.log 2>&1; }; done
[ -e $D/N256_kp6/meta.json ] || { st gen N256_kp6; python gen_decay.py --N 256 --ntraj 4 --B 4 --seed0 3000 --out $D/N256_kp6 --maps --dt_save 0.125 --nframes 65 --kp 6 > $L/gen_N256_kp6.log 2>&1; }
[ -e $D/N256_long/meta.json ] || { st gen N256_long; python gen_decay.py --N 256 --ntraj 1 --B 1 --seed0 2000 --out $D/N256_long --maps --dt_save 0.25 --nframes 161 > $L/gen_N256_long.log 2>&1; }
st rule; python b2d_rule.py --tests N256_kp6 N1024_kp6 N1024_kp12 N1024_kp24 --tag rule > $L/rule.log 2>&1
for N in 1024 4096 16384; do st e2e $N; python dye_e2e.py --N $N --tag e2e_N$N > $L/e2e_N$N.log 2>&1; done
for s in 2001 2002; do st e2e 4096 $s; python dye_e2e.py --N 4096 --seed $s --tag e2e_N4096_f$s > $L/e2e_N4096_f$s.log 2>&1; done
for N in 512 1024 2048 4096; do st long $N; python dye_long.py --N $N --tag long_N$N > $L/long_N$N.log 2>&1; done
st eq1024; python b2d_equalcost.py --truth N1024_kp6 --stride 4 --tag eq_N1024 --Nds 64 128 256 512 --Ncs 32 64 128 256 > $L/eq_N1024.log 2>&1
[ -e $D/N4096_truth/meta.json ] || { st gen N4096_truth; python gen_decay.py --N 4096 --ntraj 2 --B 2 --seed0 3000 --out $D/N4096_truth --dt_save 0.5 --nframes 17 > $L/gen_N4096_truth.log 2>&1; }
st eq4096; python b2d_equalcost.py --truth N4096_truth --tag eq_N4096 > $L/eq_N4096.log 2>&1
st ALLDONE
