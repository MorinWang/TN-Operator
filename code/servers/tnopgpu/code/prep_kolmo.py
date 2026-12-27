"""Forced Kolmogorov flow (1024^2 DNS, nu=1e-3, kf=4, drag 0.1): spectral truncation to 256^2 for training,
and a copy of the test trajectories at 1024^2 (frames every 0.2)."""
import numpy as np, torch, json, os
from common import resample
src = '/root/tnop/data/kolmo_nu1e-3_N1024'; meta = dict(nu=1e-3, dt_save=0.2, nframes=151, forcing=dict(kf=4, alpha=0.1))
for name, ids, N in (('N256_train', range(0, 6), 256), ('N256_val', [6], 256), ('N256_test', [7], 256), ('N1024_test', [7], 1024)):
    d = f'/root/tnop/data/kolmo/{name}'; os.makedirs(d, exist_ok=True)
    for i in ids:
        w = np.load(f'{src}/traj_{i:03d}.npy', mmap_mode='r')
        out = np.concatenate([resample(torch.tensor(np.ascontiguousarray(w[b:b+16])).cuda(), N).cpu().numpy() for b in range(0, w.shape[0], 16)]) if N != 1024 else np.ascontiguousarray(w)
        np.save(f'{d}/w_{i:05d}.npy', out.astype(np.float32)); print(name, i, out.shape, float(out.std()), flush=True)
    json.dump(dict(meta, N=N), open(f'{d}/meta.json', 'w'))
