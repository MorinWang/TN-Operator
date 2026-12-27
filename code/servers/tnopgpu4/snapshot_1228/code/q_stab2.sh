#!/bin/bash
# queue stab2 (12-27): the least-squares variants on 4,096 x 4,096 points, ahead of queue stab (each tag is claimed before it starts)
source /root/tnop/env.sh; cd /root/tnop/code; L=/root/tnop/logs; R=/root/tnop/results
for cfg in "4096 128" "4096 96" "4096 64"; do set -- $cfg; N=$1; c=$2
  for o in 1.0 1.5 2.0; do tag=st_N${N}_c${c}_o$o; [ -e $R/mix_$tag.done ] && continue; touch $R/mix_$tag.done; echo "$(date +%H:%M:%S) $tag"
    python mixing.py --N $N --state qtt --rank $c --chi $c --scheme os --over $o --maps lag --ckpt lagA --tag $tag > $L/mix_$tag.log 2>&1; done
done
python analyze_mix.py > $L/analyze_stab2.log 2>&1; echo "$(date +%H:%M:%S) ALLDONE"
