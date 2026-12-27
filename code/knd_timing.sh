#!/bin/bash
# Times of the Fourier grids and of the low-rank solver with no other job on the card: every other run is paused (SIGSTOP by PID)
# for the few minutes this takes and resumed afterwards. Results: results/knd_d/timing_alone.json (median seconds per time step of 0.2).
source /root/tnop/env.sh; cd /root/tnop/code; O=/root/tnop/results/knd_t; L=/root/tnop/logs; mkdir -p $O
PIDS=$(ps -eo pid,args | grep "[p]ython knd_" | awk '{print $1}')
echo "pausing: $PIDS"; for p in $PIDS; do kill -STOP $p; done
trap 'for p in $PIDS; do kill -CONT $p 2>/dev/null; done; echo resumed' EXIT
sleep 3
TS="--test twostream --pert obl --alpha 1e-3"
for cfg in "2 64" "2 128" "3 32"; do set -- $cfg; python knd_spectral.py --d $1 --N $2 $TS --steps 20 --save_every 1000 --snap 0 --tag spec_d$1_N$2 --out $O > $L/timing_spec_d$1_N$2.log 2>&1; done
for cfg in "2 64 64" "2 128 32" "2 128 64" "2 128 128" "2 128 256" "2 256 64" "2 256 128" "2 256 256" "3 32 16" "3 64 16" "3 64 32" "3 64 64" "3 128 16" "3 128 32"; do set -- $cfg; python knd_dlra.py --d $1 --N $2 --rank $3 --nsub 4 $TS --steps 20 --save_every 1000 --tag dlra_d$1_N$2_r$3_n4 --out $O > $L/timing_dlra_d$1_N$2_r$3.log 2>&1; done
python - <<'PY'
import json, glob, numpy as np, os
O = '/root/tnop/results/knd_t'; out = {}
for f in sorted(glob.glob(O + '/*.json')):
    d = json.load(open(f)); out[os.path.basename(f)[:-5]] = dict(sec=float(np.median(d['sec'][2:])), peak_GB=float(max(d['peak_GB'])), params=d.get('params', float(d['N'])**d['D']), nsteps=len(d['sec']))
json.dump(out, open('/root/tnop/results/knd_d/timing_alone.json', 'w'), indent=1); print(json.dumps(out, indent=1))
PY
