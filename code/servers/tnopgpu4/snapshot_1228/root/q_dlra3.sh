#!/bin/bash
L=/root/tnop/logs
while ! grep -q ALLDONE2 $L/q_dlra2.log; do sleep 30; done
bash /root/tnop/q_dlra1.sh > $L/q_dlra1b.log 2>&1      # reruns whatever failed (no .done file)
bash /root/tnop/q_dlra2.sh >> $L/q_dlra1b.log 2>&1
echo ALLDONE3 >> $L/q_dlra1b.log
