"""The stirred dye through its mixing time (eight time units stir the dye but do not mix it;
does the storage still follow the front when filaments fill the box and merge?).
The dye of mixing.py is moved on the full N x N grid by the maps of a long simulation (gen_decay.py --maps, 40 time units).
Every 4 steps: front length (total variation), variance, and the numbers that hold the field at 3% and 1% error in a
tensor train (TT-SVD), in orthonormal wavelets (best M terms) and in Fourier modes (best M terms).
usage: python dye_long.py --N 1024 --tag long_N1024"""
import argparse, json, math, time, os, numpy as np, torch, torch.nn.functional as F
from qtt import *
from common import *
from transport import dns_backtrace
p = argparse.ArgumentParser()
p.add_argument('--N', type=int, required=True); p.add_argument('--tag', required=True); p.add_argument('--seed', type=int, default=2000); p.add_argument('--data', default='/root/tnop/data/decay/N256_long')
p.add_argument('--steps', type=int, default=80); p.add_argument('--out', default='/root/tnop/results/dye_long'); p.add_argument('--every', type=int, default=4)
a = p.parse_args(); dev = 'cuda'; os.makedirs(a.out, exist_ok=True); torch.set_grad_enabled(False); torch.set_num_threads(2)
N = a.N; dx = 2*math.pi/N; dt = 0.5; sig = 0.91; kappa = (sig*dx)**2/(2*dt); nu = 5e-4
ETA = torch.tensor(np.load(f'{a.data}/map_{a.seed:05d}.npy')[:, :2]).to(dev); Wd = np.load(f'{a.data}/w_{a.seed:05d}.npy', mmap_mode='r')
xs = torch.arange(N, device=dev, dtype=torch.float64)*dx
def ic_fun(X): return 0.5*(1+torch.tanh((1.2-torch.sqrt((X[:, 0]-math.pi)**2+(X[:, 1]-math.pi)**2))/(1.5*dx)))
def rows(fun): return torch.cat([fun(torch.stack(torch.meshgrid(xs[b:b+256], xs, indexing='ij'), -1).reshape(-1, 2)).float() for b in range(0, N, 256)]).reshape(N, N)
FILT = {'haar': [1/math.sqrt(2), 1/math.sqrt(2)],
        'db2': [0.48296291314469025, 0.836516303737469, 0.22414386804185735, -0.12940952255092145],
        'db4': [0.23037781330885523, 0.7148465705525415, 0.6308807679295904, -0.02798376941698385, -0.18703481171888114, 0.030841381835986965, 0.032883011666982945, -0.010597401784997278]}
def wavelet_sq(c, name):
    h = torch.tensor(FILT[name], dtype=torch.float64, device=dev); n = len(h); g = torch.tensor([(-1)**k*float(h[n-1-k]) for k in range(n)], dtype=torch.float64, device=dev)
    def split(x, dim):
        x = x.transpose(dim, -1); s = x.shape; y = F.pad(x.reshape(-1, 1, s[-1]), (0, n-1), mode='circular')
        lo = F.conv1d(y, h.view(1, 1, -1), stride=2).reshape(*s[:-1], -1).transpose(dim, -1); hi = F.conv1d(y, g.view(1, 1, -1), stride=2).reshape(*s[:-1], -1).transpose(dim, -1)
        return lo, hi
    x = (c - c.mean()).double(); out = []; tot = float((x*x).sum())
    while x.shape[-1] >= 2*n and x.shape[-1] > 4:
        lo, hi = split(x, 0); ll, lh = split(lo, 1); hl, hh = split(hi, 1); del lo, hi
        out += [(lh*lh).reshape(-1).float(), (hl*hl).reshape(-1).float(), (hh*hh).reshape(-1).float()]; x = ll
    out.append((x*x).reshape(-1).float()); return torch.cat(out), tot
def count_for(sq, tot, eps):
    s, _ = torch.sort(sq); cs = torch.cumsum(s.double(), 0); return int(sq.numel() - int(torch.searchsorted(cs, torch.tensor(eps*eps*tot, dtype=torch.float64, device=dev))))
def storage(c):
    out = {}
    for eps in (0.03, 0.01):
        ch = torch.fft.fft2((c - c.mean()).double()); sq = (ch.abs()**2).reshape(-1).float(); o = dict(fourier=count_for(sq, float(sq.double().sum()), eps)); del ch, sq
        for name in FILT:
            sq, tot = wavelet_sq(c, name); o['wavelet_' + name] = count_for(sq, tot, eps); del sq
        cc, _ = tt_svd(c - c.mean(), eps=eps); o['tt_svd'] = tt_params(cc); o['tt_chi'] = max(tt_bonds(cc)); out[str(eps)] = o
    return out
log = dict(args=vars(a), N=N, kappa=kappa, Sc=nu/kappa, steps=[]); c = rows(ic_fun); t0 = time.time(); var0 = float(c.var())
for j in range(a.steps+1):
    tv = float(((torch.roll(c, -1, 0)-c).abs() + (torch.roll(c, -1, 1)-c).abs()).sum())
    rec = dict(step=j, t=j*dt, tv=tv, front_cells=tv/(4/math.pi), var=float(c.var()), var_rel=float(c.var())/var0, w_rms=float(np.asarray(Wd[2*j]).std()), sec=time.time()-t0)
    if j % a.every == 0:
        rec['storage'] = storage(c)
        if j % 16 == 0: np.save(f'{a.out}/{a.tag}_s{j}_lo.npy', resample(c[None], min(N, 1024))[0].cpu().numpy().astype(np.float16))
    log['steps'].append(rec); print(json.dumps(rec), flush=True); json.dump(log, open(f'{a.out}/{a.tag}.json', 'w'))
    if j == a.steps: break
    etas = [ETA[2*j+1], ETA[2*j]]; cd = diffuse(c[None], kappa*dt)[0]
    c = rows(lambda Xb: sample_periodic(cd[None, None], dns_backtrace(etas, Xb).float()[None, :, None, :], 'bicubic')[0, 0, :, 0]); del cd
