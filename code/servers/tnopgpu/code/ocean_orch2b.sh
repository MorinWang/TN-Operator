#!/bin/bash
# final pass of the ocean stream, unattended: when the 12 runs of the second protocol (best validated epoch) and the first rollout
# run are trained, archive the first-protocol seed-0 results, bring the new models to results/ocean and run the test-period
# evaluation with one worker on GPU 2 and one on GPU 0.
R=/root/tnop/results/ocean; cd /root/tnop/code
need="flowmap_s0 direct_s0 disp_s0 flowmap_s1 direct_s1 disp_s1 flowmap_s2 direct_s2 disp_s2 flowmap_nrt_s0 flowmap_free_s0 disp_plain_s0"
while true; do ok=1; for n in $need; do [ -f $R/v2/$n.pt ] || ok=0; done; [ -f $R/ar_s0.pt ] || [ -f $R/v2/ar_s0.pt ] || ok=0; [ $ok = 1 ] && break; sleep 60; done
while pgrep -f "ocean_eval.py" > /dev/null; do sleep 30; done          # the first-pass evaluation must have finished
mkdir -p $R/v1_last_epoch
for n in flowmap_s0 direct_s0 disp_s0; do mv $R/$n.pt $R/$n.json $R/v1_last_epoch/ 2>/dev/null; done
for f in eval_grid.json eval_grid_arrays.npz eval_drifter.json eval_drifter_arrays.npz eval_drifter_examples.npz eval_tracer.json eval_tracer_images.npz eval_examples.npz; do cp $R/$f $R/v1_last_epoch/ 2>/dev/null; done
for n in $need; do cp $R/v2/$n.pt $R/v2/$n.json $R/; done
for n in ar_s0 ar_s1 ar_s2; do [ -f $R/v2/$n.pt ] && cp $R/v2/$n.pt $R/v2/$n.json $R/; done
echo "[$(date +%m-%d\ %H:%M)] final evaluation starts" >> /root/tnop/logs/ocean_runq.log
bash ocean_runq3.sh 0 /root/tnop/queue/ocean_jobs_eval2.txt /root/tnop/queue/ocean_claims_eval2 > /root/tnop/logs/ocean_runq_eval2_gpu0.out 2>&1 &
sleep 5
bash ocean_runq3.sh 2 /root/tnop/queue/ocean_jobs_eval2.txt /root/tnop/queue/ocean_claims_eval2 > /root/tnop/logs/ocean_runq_eval2_gpu2.out 2>&1
wait
echo "[$(date +%m-%d\ %H:%M)] final evaluation done" >> /root/tnop/logs/ocean_runq.log
