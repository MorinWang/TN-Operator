#!/bin/bash
# queue stab (12-27): equal-budget control of the two cross-interpolation forms: rows sampled per column
source /root/tnop/env.sh; cd /root/tnop/code; L=/root/tnop/logs; R=/root/tnop/results
run() { tag=$1; shift; [ -e $R/mix_$tag.done ] && return; echo "$(date +%H:%M:%S) $tag"; python mixing.py "$@" --maps lag --ckpt lagA --tag $tag > $L/mix_$tag.log 2>&1; touch $R/mix_$tag.done; }
for N in 1024 2048 4096; do run lag_dense_N$N --N $N --state dense; done
for cfg in "1024 32" "1024 64" "1024 96" "1024 128" "2048 48" "2048 64" "2048 96" "2048 128" "4096 64" "4096 96" "4096 128"; do set -- $cfg; N=$1; c=$2
  for o in 1.0 1.5 2.0 3.0; do run st_N${N}_c${c}_o$o --N $N --state qtt --rank $c --chi $c --scheme os --over $o; done
  run st_N${N}_c${c}_sq --N $N --state qtt --rank $((c*3/2)) --chi $c --scheme sq
  run st_N${N}_c${c}_sq1 --N $N --state qtt --rank $c --chi $c --scheme sq
done
python analyze_mix.py > $L/analyze_stab.log 2>&1
echo "$(date +%H:%M:%S) ALLDONE"
