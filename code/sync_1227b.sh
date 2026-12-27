#!/bin/bash
# pull the results of the review-round runs on tnopgpu4 (12-27): summaries, slices and field histories; no datasets, no snapshots
cd "$(dirname "$0")/.."; S=tnopgpu4:/root/tnop/results
mkdir -p results/rule results/e2e results/replay results/knd_h results/dye_long results/stab
rsync -az --timeout=60 $S/rule/ results/rule/
rsync -az --timeout=60 $S/e2e/ results/e2e/
rsync -az --timeout=60 --exclude='*.done' $S/replay/ results/replay/
rsync -az --timeout=60 --exclude='snap' --exclude='*.done' $S/knd_h/ results/knd_h/
rsync -az --timeout=60 $S/dye_long/ results/dye_long/
rsync -az --timeout=60 --include='mix_st_*.json' --include='mix_lag_dense_N*.json' --include='mix_compare.json' --exclude='*' $S/ results/stab/
rsync -az --timeout=60 tnopgpu4:/root/tnop/results/knd_d/ts_obl_d2_pairs_N256_r256_cubic_long.json results/knd_d/
du -sh results/rule results/e2e results/replay results/knd_h results/dye_long results/stab 2>/dev/null
rsync -az --timeout=60 --include='*.json' --exclude='*' tnopgpu4:/root/tnop/results/knd_t/ results/knd_t/
