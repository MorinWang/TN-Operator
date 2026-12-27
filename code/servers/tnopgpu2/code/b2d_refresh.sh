#!/bin/bash
# While the sweeps run: every 40 minutes evaluate whatever is finished and rebuild the tables (finished pairs are
# skipped, one evaluation at a time). Stops when b2d_finish.sh has done the final pass.
cd /root/tnop/code; PY=/root/tnop/venv/bin/python
while ! grep -q B2D_ALL_DONE ../logs/b2d/finish.log 2>/dev/null; do
  for part in kolmo closure ablate decay dye jac kolmo_hi; do ./b2d_run_evals.sh $part; done
  CUDA_VISIBLE_DEVICES=2 $PY b2d_closure.py > ../logs/b2d/closure.txt 2>&1; $PY b2d_summary.py > /dev/null 2>&1
  echo "[$(date)] refreshed" >> ../logs/b2d/refresh.log; sleep 2400
done
