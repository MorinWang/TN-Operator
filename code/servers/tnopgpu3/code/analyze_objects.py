"""How large is each object? QTT parameters and Fourier low-pass degrees of freedom at equal relative error for
(i) the backward flow map (one step and accumulated over longer times), (ii) the vorticity, (iii) the stirred dye.
Also the same comparison for vorticity across resolutions (physics-scaled viscosity)."""
import json, os, numpy as np, torch
from qtt import tt_svd, tt_params, tt_bonds
D = '/root/tnop/data/decay'; R = '/root/tnop/results'; dev = 'cuda'; out = {}
def fourier_dof(w, eps):
    P = (torch.fft.fft2(w).abs()**2).reshape(-1); N = w.shape[-1]
    k = torch.fft.fftfreq(N, 1.0/N, device=w.device); kx, ky = torch.meshgrid(k, k, indexing='ij')
    c = torch.cumsum(P[torch.argsort((kx**2+ky**2).reshape(-1))], 0)
    return int(torch.searchsorted(c, c[-1]*(1-eps**2)))+1
def size(f, eps):
    f = f - f.mean(); c, _ = tt_svd(f, eps=eps); return dict(qtt=tt_params(c), chi=max(tt_bonds(c)), fourier=fourier_dof(f, eps), grid=f.numel())
for eps in (0.03, 0.01):
    o = out.setdefault(str(eps), {})
    for N in (256, 512, 1024, 2048, 4096):
        f = f'{D}/N{N}_test/w_02000.npy'
        if not os.path.exists(f): continue
        w = np.load(f, mmap_mode='r')
        o[f'vorticity_N{N}'] = {str(t): size(torch.tensor(np.ascontiguousarray(w[t])).to(dev), eps) for t in (0, 8, 16, 24, 32)}
    for N in (256, 1024):
        f = f'{D}/N{N}_test/map_02000.npy'
        if not os.path.exists(f): continue
        m = np.load(f, mmap_mode='r')     # (32,4,N,N): interval x,y ; cumulative x,y
        o[f'map_step_N{N}'] = {str(t): size(torch.tensor(np.ascontiguousarray(m[t, 0])).to(dev), eps) for t in (7, 15, 23, 31)}
        o[f'map_cumulative_N{N}'] = {str(t): size(torch.tensor(np.ascontiguousarray(m[t, 2])).to(dev), eps) for t in (0, 1, 3, 7, 15, 23, 31)}
    for N in (1024, 4096):
        o[f'dye_N{N}'] = {}
        for s in (0, 4, 8, 12, 16):
            f = f'{R}/mix/dns_dense_N{N}_s{s}_full.npy'
            if os.path.exists(f): o[f'dye_N{N}'][str(s)] = size(torch.tensor(np.load(f).astype(np.float32)).to(dev), eps)
    for k, v in o.items(): print(eps, k, {t: (x['qtt'], x['fourier']) for t, x in v.items()}, flush=True)
json.dump(out, open(f'{R}/objects.json', 'w'), indent=1)
