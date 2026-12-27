#!/bin/bash
# knd_worker.sh LIST [THREADS]: run the jobs of LIST (lines "tag|arguments of knd_vlasov.py") that nobody has taken yet, in order.
# A job is taken by creating the directory locks/<tag>; the list is read again after every job, so lines can be appended.
# All knd jobs share one private CUDA multi-process service (own pipe directory), so they do not time-slice against each other.
LIST=$1; export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=${2:-2}
export CUDA_MPS_PIPE_DIRECTORY=/root/tnop/logs/knd/mps CUDA_MPS_LOG_DIRECTORY=/root/tnop/logs/knd/mpslog
P=/root/tnop/venv/bin/python; LG=/root/tnop/logs/knd; mkdir -p $LG/locks; cd /root/tnop/code
while true; do
  took=0
  while IFS='|' read -r tag args; do
    [ -z "$tag" ] && continue
    case "$tag" in \#*) continue;; esac
    mkdir $LG/locks/$tag 2>/dev/null || continue
    echo "[$(date +%H:%M:%S)] $$ START $tag" >> $LG/worker.log
    $P knd_vlasov.py --tag $tag $args > $LG/$tag.out 2>&1
    echo "[$(date +%H:%M:%S)] $$ END $tag rc=$?" >> $LG/worker.log
    took=1; break
  done < $LIST
  if [ $took = 0 ]; then [ -e $LIST.stop ] && break; sleep 30; fi
done
