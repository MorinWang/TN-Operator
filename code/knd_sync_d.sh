#!/bin/bash
# Local helper: pull the results of the fourth server (tnopgpu4, 12-27: low-rank baseline, dye baselines, long cubic run).
# All JSON go to results/knd_d (the reruns of the Fourier grids there keep their own timings); the new tags are also linked into results/knd for the figure scripts.
set -e
L=$(cd "$(dirname "$0")/.." && pwd); mkdir -p $L/results/knd_d/slices $L/results/dye_base
rsync -az --include='*.json' --exclude='*' tnopgpu4:/root/tnop/results/knd_d/ $L/results/knd_d/
rsync -az --include='*_dlra_*_xv.npy' --include='*cubic_long*_xv.npy' --include='ts_obl_d3_spec_N32_s*_xv.npy' --exclude='*' tnopgpu4:/root/tnop/results/knd_d/slices/ $L/results/knd_d/slices/
rsync -az --include='*.json' --include='*.npy' --exclude='*' tnopgpu4:/root/tnop/results/dye_base/ $L/results/dye_base/
cd $L/results/knd_d; for f in *_dlra_*.json *_dt05.json; do [ -e "$f" ] && cp -f "$f" ../knd/; done
[ -e ts_obl_d2_pairs_N256_r256_cubic_long.json ] && python3 -I - <<'PY'
import json
new = json.load(open('ts_obl_d2_pairs_N256_r256_cubic_long.json')); old = json.load(open('../knd/ts_obl_d2_pairs_N256_r256_cubic_long.json'))
if len(new['steps']) > len(old['steps']): json.dump(new, open('../knd/ts_obl_d2_pairs_N256_r256_cubic_long.json', 'w')); print('cubic long run updated to step', len(new['steps'])-1)
PY
cp -f slices/*_dlra_*_xv.npy ../knd/slices/ 2>/dev/null || true
du -sh $L/results/knd_d
