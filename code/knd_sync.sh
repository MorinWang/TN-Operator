#!/bin/bash
# Local helper: pull the knd result files that the figure and the paper need (JSON and the slices used by figs/fig_knd.py),
# then rebuild the figure. The server keeps the large snapshots; nothing is computed here.
set -e
L=$(cd "$(dirname "$0")/.." && pwd); mkdir -p $L/results/knd/slices
rsync -az --include='*.json' --exclude='*' tnopgpu3:/root/tnop/results/knd/ $L/results/knd/
rsync -az --include='*.json' --exclude='*' tnopgpu2:/root/tnop/results/knd_b/ $L/results/knd/ || true      # long-time bond scan on the 4090s
rsync -az --include='*.json' --exclude='*' tnopgpu:/root/tnop/results/knd_c/ $L/results/knd/ || true       # long-time runs on the A16s
rsync -az --include='lin_sum_d3_dense_N32_s*_xv.npy' --include='lin_sum_d3_pairs_N1024_r64_s*_xv*.npy' --include='lin_sum_d3_pairs_N256_r64_s*_xv.npy' --include='lin_sum_d3_pairs_N32_r64_s*_xv.npy' \
      --include='ts_obl_d3_*_s*_xv.npy' --include='ts_obl_d2_dense_N128_s*_xv.npy' --include='ts_obl_d2_pairs_N1024_r64_s250_xv.npy' --include='ts_obl_d2_pairs_N128_r*_s250_xv.npy' --exclude='*' tnopgpu3:/root/tnop/results/knd/slices/ $L/results/knd/slices/
for src in tnopgpu3:/root/tnop/results/knd/slices/ tnopgpu2:/root/tnop/results/knd_b/slices/ tnopgpu:/root/tnop/results/knd_c/slices/; do
  rsync -az --include='*_long_s*_xv.npy' --exclude='*' $src $L/results/knd/slices/ || true      # long runs: spectral grids and bond scan
done
python3 -I $L/code/knd_summary_md.py > /dev/null; du -sh $L/results/knd; cd $L/figs && python3 fig_knd.py 2>&1 | grep -v findfont; [ -e fig4p.py ] && python3 fig4p.py 2>&1 | grep -v findfont
