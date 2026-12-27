#!/bin/bash
# queue 2d3 (12-27): flows that strain the rule, blind estimate, rollouts, sharp fields, longer dye rollouts
source /root/tnop/env.sh; cd /root/tnop/code; D=/root/tnop/data/decay; L=/root/tnop/logs
st() { echo "$(date +%H:%M:%S) $*"; }
[ -e $D/N1024_s53/meta.json ] || { st gen N1024_s53; python gen_decay.py --N 1024 --ntraj 4 --B 4 --seed0 3000 --out $D/N1024_s53 --maps --dt_save 0.125 --nframes 65 --slope 1.6667 --kmin 4 --kmaxic 128 --nu 5e-6 --t0 0.25 > $L/gen_N1024_s53.log 2>&1; }
[ -e $D/N512_kolmo/meta.json ] || { st gen N512_kolmo; python gen_decay.py --N 512 --ntraj 4 --B 4 --seed0 3000 --out $D/N512_kolmo --maps --dt_save 0.05 --nframes 65 --kf 4 --alpha 0.1 --nu 1e-3 --t0 30 > $L/gen_N512_kolmo.log 2>&1; }
st rule4; python b2d_rule.py --tests N256_kp6 N1024_kp6 N1024_kp12 N1024_kp24 N1024_s53 N512_kolmo --tag rule4 > $L/rule4.log 2>&1
st rollmap; python b2d_rollmap.py --tests N256_kp6 N1024_kp6 N1024_kp24 N1024_s53 --tag rollmap > $L/rollmap.log 2>&1
for N in 1024 4096 16384; do st onestep $N; python dye_onestep.py --N $N --tag one_N$N > $L/one_N$N.log 2>&1; done
for N in 1024 4096; do st e2elong $N; python dye_e2e.py --N $N --steps 80 --data $D/N256_long --models operator coarse64p coarse128p frozen --tag e2elong_N$N > $L/e2elong_N$N.log 2>&1; done
st gen truth 3002-3003; python gen_decay.py --N 4096 --ntraj 4 --B 2 --seed0 3000 --out $D/N4096_truth --dt_save 0.5 --nframes 17 > $L/gen_N4096_truth2.log 2>&1
st ALLDONE
