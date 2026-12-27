#!/bin/bash
# short status of the b2d stream
cd /root/tnop
for L in A B C D E; do [ -f queue/b2d_$L.txt ] && echo "$L: $(grep -c END logs/b2d/q_$L.log 2>/dev/null)/$(wc -l < queue/b2d_$L.txt) | $(tail -n 1 logs/b2d/q_$L.log 2>/dev/null | sed -E 's/.*--name ([^ ]+).*/\1/; s/^\[.*\] //' | cut -c1-60)"; done
echo "gpu2 queue: $(grep -c END logs/gpuq2.log)/$(wc -l < queue/gpu2.txt) | $(tail -n 1 logs/gpuq2.log | sed -E 's/.*--name ([^ ]+).*/\1/' | cut -c1-70)"
echo "failed: $(grep -h 'rc=[1-9]' logs/b2d/q_*.log logs/gpuq2.log | wc -l) | runs done: $(ls results/b2d/*.pt 2>/dev/null | grep -vc _best) | $(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | grep '^2,') | $(date +%H:%M)"
