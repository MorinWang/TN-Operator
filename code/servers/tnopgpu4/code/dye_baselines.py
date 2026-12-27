"""Two alternatives to the tensor train for the stirred dye (contour and
characteristic-map methods and adaptive grids also follow fronts).
The dye of mixing.py is moved on the full grid by the maps of the flow-map operator (the reference), and from it:
  1. stored maps (characteristic mapping without remapping): the 16 coarse maps are kept and the dye at the final time
     is the initial dye read at the composed map, c0(Phi_1 o ... o Phi_n). No interpolation of the field and no
     diffusion, so the difference from the reference is the diffusion that this state cannot carry.
  2. adaptive multiresolution storage: the number of coefficients of an orthonormal wavelet basis (Haar, Daubechies 4
     and 8 taps) that holds the reference field at 3% and 1% error, the storage an adaptive grid aims at, next to the
     numbers of a truncated Fourier series and of a tensor train (TT-SVD) at the same error.
usage: python dye_baselines.py --N 4096 --tag dyebase_N4096"""
import argparse, json, math, time, os, numpy as np, torch, torch.nn.functional as F
from qtt import *
from common import *
from models import FlowMapNO
from transport import backtrace
p = argparse.ArgumentParser()
p.add_argument('--N', type=int, required=True); p.add_argument('--tag', required=True); p.add_argument('--ckpt', default='lagA'); p.add_argument('--seed', type=int, default=2000)
p.add_argument('--steps', type=int, default=16); p.add_argument('--out', default='/root/tnop/results/dye_base')
a = p.parse_args(); dev = 'cuda'; R = '/root/tnop/results'; os.makedirs(a.out, exist_ok=True); torch.set_grad_enabled(False)
N = a.N; dx = 2*math.pi/N; dt = 0.5; sig = 0.91; kappa = (sig*dx)**2/(2*dt); nu = 5e-4
W = torch.tensor(np.load(f'/root/tnop/data/decay/N256_test/w_{a.seed:05d}.npy')[::2]).to(dev)
cfg = json.load(open(f'{R}/{a.ckpt}.json'))['args']; net = FlowMapNO(dt, cfg['Nc'], cfg['K'], cfg['width'] or 32, cfg['modes'] or 16).to(dev).eval(); net.load_state_dict(torch.load(f'{R}/{a.ckpt}.pt'), strict=False)
xs = torch.arange(N, device=dev, dtype=torch.float64)*dx
def ic_fun(X): return 0.5*(1+torch.tanh((1.2-torch.sqrt((X[:, 0]-math.pi)**2+(X[:, 1]-math.pi)**2))/(1.5*dx)))
def rows(fun):
    return torch.cat([fun(torch.stack(torch.meshgrid(xs[b:b+256], xs, indexing='ij'), -1).reshape(-1, 2)).float() for b in range(0, N, 256)]).reshape(N, N)

# ---- orthonormal periodic wavelet transforms
FILT = {'haar': [1/math.sqrt(2), 1/math.sqrt(2)],
        'db2': [0.48296291314469025, 0.836516303737469, 0.22414386804185735, -0.12940952255092145],
        'db4': [0.23037781330885523, 0.7148465705525415, 0.6308807679295904, -0.02798376941698385, -0.18703481171888114, 0.030841381835986965, 0.032883011666982945, -0.010597401784997278]}
def wavelet_sq(c, name):
    """squared coefficients of all detail bands of the periodic orthonormal transform of c - mean (one flat tensor)"""
    h = torch.tensor(FILT[name], dtype=torch.float64, device=dev); n = len(h); g = torch.tensor([(-1)**k*float(h[n-1-k]) for k in range(n)], dtype=torch.float64, device=dev)
    def split(x, dim):                                   # periodic filter and downsample along dim
        x = x.transpose(dim, -1); s = x.shape; y = F.pad(x.reshape(-1, 1, s[-1]), (0, n-1), mode='circular')
        lo = F.conv1d(y, h.view(1, 1, -1), stride=2).reshape(*s[:-1], -1).transpose(dim, -1); hi = F.conv1d(y, g.view(1, 1, -1), stride=2).reshape(*s[:-1], -1).transpose(dim, -1)
        return lo, hi
    x = (c - c.mean()).double(); out = []; tot = float((x*x).sum())
    while x.shape[-1] >= 2*n and x.shape[-1] > 4:
        lo, hi = split(x, 0); ll, lh = split(lo, 1); hl, hh = split(hi, 1); del lo, hi
        out += [(lh*lh).reshape(-1).float(), (hl*hl).reshape(-1).float(), (hh*hh).reshape(-1).float()]; x = ll
    out.append((x*x).reshape(-1).float()); sq = torch.cat(out); return sq, tot
def count_for(sq, tot, eps):
    """fewest coefficients whose omission leaves at most eps relative error (best M-term approximation)"""
    s, _ = torch.sort(sq); cs = torch.cumsum(s.double(), 0); drop = int(torch.searchsorted(cs, torch.tensor(eps*eps*tot, dtype=torch.float64, device=dev)))
    return int(sq.numel() - drop)
def fourier_count(c, eps):
    ch = torch.fft.fft2((c - c.mean()).double()); sq = (ch.abs()**2).reshape(-1).float(); tot = float(sq.double().sum())
    return count_for(sq, tot, eps)
def storage(c):
    out = {}
    for eps in (0.03, 0.01):
        o = dict(fourier=fourier_count(c, eps))
        for name in FILT:
            sq, tot = wavelet_sq(c, name); o['wavelet_' + name] = count_for(sq, tot, eps); del sq
        if N <= 4096:
            cc, _ = tt_svd(c - c.mean(), eps=eps); o['tt_svd'] = tt_params(cc); o['tt_chi'] = max(tt_bonds(cc))
        out[str(eps)] = o
    return out

log = dict(args=vars(a), N=N, kappa=kappa, Sc=nu/kappa, steps=[]); w = W[0:1].clone(); Vs = []
c = rows(ic_fun)
for j in range(a.steps+1):
    rec = dict(step=j, t=j*dt, tv=float(((torch.roll(c, -1, 0)-c).abs() + (torch.roll(c, -1, 1)-c).abs()).sum()), var=float(c.var()))
    if j % 4 == 0:
        rec['storage'] = storage(c); rec['front_cells'] = rec['tv']/(4/math.pi)
        if j > 0:                                        # stored maps: the initial dye at the composed map
            def comp(X):
                for V in reversed(Vs): X = backtrace(V, X, dt)
                return ic_fun(X)
            t0 = time.time(); cm = rows(comp); d = cm - c
            rec['maps'] = dict(rel_l2=float(torch.linalg.vector_norm(d)/torch.linalg.vector_norm(c - c.mean())), front_shift_cells=float(((cm > 0.5) != (c > 0.5)).sum())/rec['tv'],
                               tv=float(((torch.roll(cm, -1, 0)-cm).abs() + (torch.roll(cm, -1, 1)-cm).abs()).sum()), var=float(cm.var()), numbers=int(sum(v.shape[0] for v in Vs)*cfg['Nc']**2), sec=time.time()-t0)
            z = 512; x0 = int(0.62*N); y0 = int(0.38*N); np.save(f'{a.out}/{a.tag}_s{j}_zoom_ref.npy', c[x0:x0+z, y0:y0+z].cpu().numpy().astype(np.float16)); np.save(f'{a.out}/{a.tag}_s{j}_zoom_maps.npy', cm[x0:x0+z, y0:y0+z].cpu().numpy().astype(np.float16)); del cm, d
    log['steps'].append(rec); print(json.dumps(rec), flush=True); json.dump(log, open(f'{a.out}/{a.tag}.json', 'w'))
    if j == a.steps: break
    V = net.velocities(w, torch.full((1,), nu, device=dev))[0]; Vs.append(V.clone()); w = net(w, torch.full((1,), nu, device=dev))
    cd = diffuse(c[None], kappa*dt)[0]
    c = rows(lambda Xb: sample_periodic(cd[None, None], backtrace(V, Xb, dt).float()[None, :, None, :], 'bicubic')[0, 0, :, 0].double()); del cd
