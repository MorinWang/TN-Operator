#!/bin/bash
# Local side: copies the result tables of the b2d stream from tnopgpu2 (JSON and the small dye crops only, no checkpoints).
# usage: b2d_sync.sh            once
#        b2d_sync.sh loop HOURS every 10 minutes for HOURS hours (default 48), then exits by itself
DST="$(cd "$(dirname "$0")/.." && pwd)/results/b2d"; mkdir -p $DST
one() { rsync -az --timeout=60 --include='*.json' --include='*.md' --include='dye/' --include='dye/*.npy' --exclude='*' tnopgpu2:/root/tnop/results/b2d/ $DST/ 2>/dev/null; }
if [ "$1" = loop ]; then
  end=$(( $(date +%s) + ${2:-48}*3600 )); echo $$ > $DST/_sync.pid
  while [ $(date +%s) -lt $end ]; do one; sleep 600; done; rm -f $DST/_sync.pid
else one; fi
