#!/bin/bash
# queue 2d2 (12-27): second pass of the 2D measurements (first-order prediction; front statistics per supplier)
source /root/tnop/env.sh; cd /root/tnop/code; L=/root/tnop/logs
while pgrep -f "[q]_2d.sh" > /dev/null; do sleep 20; done
echo skip rule2
for N in 1024 4096 16384; do echo "$(date +%H:%M:%S) e2e $N"; python dye_e2e.py --N $N --tag e2e_N$N > $L/e2e_N$N.log 2>&1; done
echo "$(date +%H:%M:%S) ALLDONE"
