#!/bin/bash
# Waits until every lane of the b2d stream and its lines in the GPU-2 queue are finished, then runs all evaluations,
# the tables and the closure analysis once more on the quiet card (out-of-memory cases are repeated there).
cd /root/tnop; PY=/root/tnop/venv/bin/python
while true; do
  busy=0
  for L in A B C D E; do [ -f queue/b2d_$L.txt ] && [ "$(grep -c START logs/b2d/q_$L.log 2>/dev/null || echo 0)" -lt "$(wc -l < queue/b2d_$L.txt)" ] && busy=1; done
  [ "$(grep -c START logs/gpuq2.log)" -lt "$(wc -l < queue/gpu2.txt)" ] && busy=1
  pgrep -f "b2d_trai[n].py" > /dev/null && busy=1
  [ $busy = 0 ] && break; sleep 120
done
cd code; echo "[$(date)] all lanes finished" >> ../logs/b2d/finish.log
# safety net: any training line whose run has no result (for example killed by an out-of-memory error on the shared card) is run again, one at a time
export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1
cat ../queue/b2d_*.txt ../queue/gpu2.txt | grep "b2d_train.py --name " | while read -r line; do
  name=$(echo "$line" | sed -E 's/.*--name ([^ ]+).*/\1/')
  [ -f ../results/b2d/$name.pt ] || { echo "[$(date)] rerun $name" >> ../logs/b2d/finish.log; bash -c "$line"; }
done
echo "[$(date)] all training finished, final evaluation" >> ../logs/b2d/finish.log
export WAIT=1
for part in jac dye dye_b ablate kolmo kolmo_hi closure; do ./b2d_run_evals.sh $part; echo "[$(date)] $part done" >> ../logs/b2d/finish.log; done
RETRY=1 ./b2d_run_evals.sh decay; echo "[$(date)] decay done" >> ../logs/b2d/finish.log
CUDA_VISIBLE_DEVICES=2 $PY b2d_closure.py > ../logs/b2d/closure.txt 2>&1; CUDA_VISIBLE_DEVICES=2 $PY b2d_timing.py --tag timing_quiet > ../logs/b2d/timing_quiet.out 2>&1; $PY b2d_summary.py > /dev/null 2>&1; echo "[$(date)] B2D_ALL_DONE" >> ../logs/b2d/finish.log
