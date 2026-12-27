#!/bin/bash
# the dye comparisons on the two further test flows (seeds 2001, 2002)
source /root/tnop/env.sh; cd /root/tnop/code; L=/root/tnop/logs
for s in 2001 2002; do
  python dye_baselines.py --N 4096 --seed $s --tag dyebase_N4096_f$s > $L/dyebase_N4096_f$s.log 2>&1
  python dye_baselines.py --N 16384 --seed $s --tag dyebase_N16384_f$s > $L/dyebase_N16384_f$s.log 2>&1
  python mixing.py --N 4096 --maps dns --state dense --seed $s --tag dns_dense_N4096_f$s > $L/mix_dns_dense_N4096_f$s.log 2>&1
  python dye_direct.py --N 4096 --M 8192 --seed $s --mixtag dns_dense_N4096_f$s > $L/direct_N4096_M8192_f$s.log 2>&1
done
echo FLOWSDONE >> $L/q_flows.log
