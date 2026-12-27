#!/bin/bash
# knd_worker_heavy.sh LIST: like knd_worker.sh but outside the private multi-process service (own GPU context). Grid runs are
# throughput-bound; inside the service they starve the latency-bound tensor-train jobs, so they run here, one at a time.
LIST=$1; export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
P=/root/tnop/venv/bin/python; LG=/root/tnop/logs/knd; mkdir -p $LG/locks; cd /root/tnop/code
while true; do
  took=0
  while IFS='|' read -r tag args; do
    [ -z "$tag" ] && continue
    case "$tag" in \#*) continue;; esac
    mkdir $LG/locks/$tag 2>/dev/null || continue
    echo "[$(date +%H:%M:%S)] $$ START $tag (heavy)" >> $LG/worker.log
    $P knd_vlasov.py --tag $tag $args > $LG/$tag.out 2>&1
    echo "[$(date +%H:%M:%S)] $$ END $tag rc=$?" >> $LG/worker.log
    took=1; break
  done < $LIST
  if [ $took = 0 ]; then [ -e $LIST.stop ] && break; sleep 30; fi
done
