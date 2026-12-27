#!/bin/bash
# 12-27: the check without a reference in four dimensions, on a light quadrature (8 x 8 positions, 384 x 384 velocities):
# the field of the density of the distribution read along a history against the field that the solver stored.
source /root/tnop/env.sh; cd /root/tnop/code; O=/root/tnop/results/knd_h; RP=/root/tnop/results/replay; L=/root/tnop/logs; H=$O/hist
for t in ts70_d2_spec_N128 ts70_d2_spec_N32 ts70_d2_spec_N64 ts70_d2_dlra_N64_r64; do
  [ -e $RP/dn4_$t.json ] && continue
  echo "$(date +%H:%M:%S) dn4_$t"; python knd_replay4.py --tag dn4_$t --out $RP --hist $H/${t}_rhoh.npy --hstep 0.05 --d 2 --mode density --N 8 --M 384 --t 40 50 > $L/dn4_$t.log 2>&1
done
echo ALLDONE
