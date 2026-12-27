#!/bin/bash
# usage: ocean_runq.sh GPU [JOBFILE] [CLAIMDIR]  -- runs the jobs of JOBFILE that no other worker has claimed yet, one at a time.
# A job line is "NAME | command"; a worker claims it by creating queue/ocean_claims/NAME (mkdir is atomic). Several workers can share the list.
# A job that fails (for instance out of GPU memory on the shared card) is released again, at most twice.
G=$1; F=${2:-/root/tnop/queue/ocean_jobs.txt}; CL=${3:-/root/tnop/queue/ocean_claims}; mkdir -p $CL
export CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=2
cd /root/tnop/code
n=0
while true; do
  total=$(wc -l < $F); [ $n -ge $total ] && break
  n=$((n+1)); line=$(sed -n "${n}p" $F); name=$(echo "$line" | cut -d'|' -f1 | tr -d ' '); cmd=$(echo "$line" | cut -d'|' -f2-)
  [ -z "$name" ] && continue
  mkdir $CL/$name 2>/dev/null || continue
  echo "[$(date +%m-%d\ %H:%M)] gpu$G START $name" >> /root/tnop/logs/ocean_runq.log
  bash -c "$cmd" > /root/tnop/logs/ocean_$name.out 2>&1; rc=$?
  echo "[$(date +%m-%d\ %H:%M)] gpu$G END $name rc=$rc" >> /root/tnop/logs/ocean_runq.log
  if [ $rc -ne 0 ]; then
    echo $name >> /root/tnop/queue/ocean_failed.txt
    if [ $(grep -c "^$name\$" /root/tnop/queue/ocean_failed.txt) -le 2 ]; then cp /root/tnop/logs/ocean_$name.out /root/tnop/logs/ocean_$name.failed.out; rmdir $CL/$name; sleep 120; n=0; fi
  fi
done
