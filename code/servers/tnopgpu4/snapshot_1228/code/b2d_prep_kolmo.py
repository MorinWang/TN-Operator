"""Forced Kolmogorov flow (nu=1e-3, kf=4, drag 0.1): rename the generator output traj_XXX.npy to w_XXXXX.npy
(the layout train.py expects) and write meta.json. With --trunc M also writes a spectrally truncated copy.
usage: python b2d_prep_kolmo.py RAW_DIR OUT_DIR [--trunc 256 --trunc_out DIR]"""
import argparse, glob, json, os, shutil, numpy as np, torch
from common import resample
p = argparse.ArgumentParser(); p.add_argument('raw'); p.add_argument('out'); p.add_argument('--trunc', type=int, default=None); p.add_argument('--trunc_out', default=None)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
gm = json.load(open(f'{a.raw}/meta.json')); fs = sorted(glob.glob(f'{a.raw}/traj_*.npy')); nfr = None
for i, f in enumerate(fs):
    w = np.load(f, mmap_mode='r'); nfr = w.shape[0]
    if a.trunc:
        os.makedirs(a.trunc_out, exist_ok=True)
        lo = np.concatenate([resample(torch.tensor(np.ascontiguousarray(w[b:b+16])).cuda(), a.trunc).cpu().numpy() for b in range(0, nfr, 16)])
        np.save(f'{a.trunc_out}/w_{i:05d}.npy', lo.astype(np.float32))
    del w; shutil.move(f, f'{a.out}/w_{i:05d}.npy')
meta = dict(nu=gm['nu'], dt_save=gm['dt_save'], nframes=nfr, N=gm['N'], forcing=dict(kf=gm['kf'], alpha=gm['alpha']), T_burn=gm['T_burn'], ntraj=len(fs))
json.dump(meta, open(f'{a.out}/meta.json', 'w'))
if a.trunc: json.dump(dict(meta, N=a.trunc, truncated_from=gm['N']), open(f'{a.trunc_out}/meta.json', 'w'))
print(a.out, meta, flush=True)
