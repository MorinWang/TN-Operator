#!/bin/bash
source /root/tnop/env.sh; cd /root/tnop/code; L=/root/tnop/logs
for N in 1024 2048 4096; do python mixing.py --N $N --maps dns --state dense --tag dns_dense_N$N > $L/mix_dns_dense_N$N.log 2>&1; done
python dye_direct.py --N 1024 --M 2048 > $L/direct_N1024_M2048.log 2>&1
python dye_direct.py --N 1024 --M 4096 > $L/direct_N1024_M4096.log 2>&1
python dye_direct.py --N 2048 --M 4096 > $L/direct_N2048_M4096.log 2>&1
python dye_direct.py --N 4096 --M 8192 > $L/direct_N4096_M8192.log 2>&1
echo DIRECTDONE >> $L/q_direct.log
