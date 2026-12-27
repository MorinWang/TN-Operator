#!/bin/bash
# last pass, unattended: when the three rollout-forecast runs of the second protocol are trained and the final evaluation of
# ocean_orch2.sh has finished, replace the first rollout run by them and repeat the evaluation so that every method has three seeds.
R=/root/tnop/results/ocean; cd /root/tnop/code
while true; do ok=1; for n in ar_s0 ar_s1 ar_s2; do [ -f $R/v2/$n.pt ] || ok=0; done; grep -q "final evaluation done" /root/tnop/logs/ocean_runq.log || ok=0; [ $ok = 1 ] && break; sleep 60; done
mkdir -p $R/v1_last_epoch $R/eval_one_rollout_seed
mv $R/ar_s0.pt $R/ar_s0.json $R/v1_last_epoch/ 2>/dev/null
for f in eval_grid.json eval_drifter.json eval_tracer.json eval_tracer_multi.json eval_timing.json; do cp $R/$f $R/eval_one_rollout_seed/ 2>/dev/null; done
for n in ar_s0 ar_s1 ar_s2; do cp $R/v2/$n.pt $R/v2/$n.json $R/; done
echo "[$(date +%m-%d\ %H:%M)] evaluation with three rollout seeds starts" >> /root/tnop/logs/ocean_runq.log
bash ocean_runq3.sh 0 /root/tnop/queue/ocean_jobs_eval3.txt /root/tnop/queue/ocean_claims_eval3 > /root/tnop/logs/ocean_runq_eval3_gpu0.out 2>&1 &
sleep 5
bash ocean_runq3.sh 2 /root/tnop/queue/ocean_jobs_eval3.txt /root/tnop/queue/ocean_claims_eval3 > /root/tnop/logs/ocean_runq_eval3_gpu2.out 2>&1
wait
echo "[$(date +%m-%d\ %H:%M)] evaluation with three rollout seeds done" >> /root/tnop/logs/ocean_runq.log
