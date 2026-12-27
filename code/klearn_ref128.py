"""Which 64^4 solution of the canonical two-stream case is closer to a 128^4 small-step run (read at the 64^4 nodes): the dense small-step
reference, the dense exact long step ('remap'), or the tensor-train runs with small and long steps? Also the loss of the L2 norm of f
(conserved by the exact dynamics, eroded by every interpolation). Writes results/klearn/ref128.json."""
import glob, json, os, numpy as np, torch
from qttd import tt_dense_d
from klearn_common import *
from klearn_model import field_err2
R = '/root/tnop/results/klearn'; D = '/root/tnop/data/klearn'; dev = 'cuda'; nrm = torch.linalg.vector_norm; g = lambda x: torch.tensor(np.asarray(x).astype(np.float32)).to(dev)
f128 = np.load(f'{D}/ref128/traj_0000_f.npy', mmap_mode='r'); Z128 = np.load(f'{D}/ref128/traj_0000.npz'); f64 = np.load(f'{D}/test64/traj_0000_f.npy', mmap_mode='r'); Z64 = np.load(f'{D}/test64/traj_0000.npz')
r128 = torch.tensor(Z128['rho'][:120]).to(dev); out = dict(l2_end=dict(dense128=float(Z128['l2'][120]/Z128['l2'][0]), small64=float(Z64['l2'][120]/Z64['l2'][0])), f_err={}, field_err={}, ee128=[float(x) for x in Z128['ee'][:120]])
out['field_err']['small64'] = float(field_err2(torch.tensor(Z64['rho'][:120]).to(dev)[None], r128[None]).sqrt())
with torch.no_grad():
    for q in range(1, 7):
        n = 20*q; a = g(f128[q]); rec = dict(small64=float(nrm(g(f64[n//5]) - a)/nrm(a)))
        for M in (5, 10, 20):
            p = f'{R}/remap/t0_M{M}_s{n}.npy'
            if os.path.exists(p): b = g(np.load(p)); rec[f'remap64_M{M}'] = float(nrm(b - a)/nrm(a)); out['l2_end'][f'remap64_M{M}'] = float(nrm(b)/float(Z64['l2'][0]))
        for f in sorted(glob.glob(f'{R}/tt/N64_t0_*_s{n}.pt')):
            tag = os.path.basename(f)[:-len(f'_s{n}.pt')]; b = tt_dense_d([c.to(dev).double() for c in torch.load(f)], 4).float(); rec['tt_' + tag] = float(nrm(b - a)/nrm(a))
        out['f_err'][n] = rec; print(n, {k: round(v, 4) for k, v in rec.items()}, flush=True)
    for M in (5, 10, 20):
        p = f'{R}/remap/t0_M{M}_rho.npy'
        if os.path.exists(p): out['field_err'][f'remap64_M{M}'] = float(field_err2(torch.tensor(np.load(p)).to(dev)[None], r128[None]).sqrt())
    for f in sorted(glob.glob(f'{R}/tt/N64_t0_*_rho.npy')):
        r = torch.tensor(np.load(f)).to(dev)
        if r.shape[0] == 120: out['field_err']['tt_' + os.path.basename(f)[:-8]] = float(field_err2(r[None], r128[None]).sqrt())
print(out['l2_end'], out['field_err']); json.dump(out, open(f'{R}/ref128.json', 'w'))
