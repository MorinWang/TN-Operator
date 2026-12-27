"""Mixing-limited reaction A + B -> C stirred by decaying 2D turbulence.
A starts inside a disc, B fills the rest (b0 = 1 - a0). Both diffuse with the same small diffusivity and react at
rate k:   a_t + u.grad a = kappa lap a - k a b,   b likewise,   c_t + u.grad c = kappa lap c + k a b.
Two transported fields are enough: the passive dye d = a + c (the dye of the mixing experiment) and a itself;
b = a + 1 - 2 d. One step = pull-back with diffusion (as for the dye) followed by the exact pointwise reaction over dt.
In the tensor-train state the reaction is applied inside the point evaluations of the cross interpolation, so a
pointwise nonlinearity costs nothing extra and no grid is formed.
usage: python reaction.py --N 4096 --state dense|qtt --Da 10 --tag NAME [--rank 192 --chi 192] [--maps lag --ckpt lagA]"""
import argparse, json, math, time, os, numpy as np, torch
from qtt import *
from common import *
from models import FlowMapNO, CoarseSolverMap
from transport import backtrace, dns_backtrace, Transporter
p = argparse.ArgumentParser()
p.add_argument('--N', type=int, required=True); p.add_argument('--state', default='dense'); p.add_argument('--maps', default='lag'); p.add_argument('--ckpt', default='lagA')
p.add_argument('--Da', type=float, default=10.0); p.add_argument('--rank', type=int, default=192); p.add_argument('--chi', type=int, default=192); p.add_argument('--eps', type=float, default=None)
p.add_argument('--steps', type=int, default=16); p.add_argument('--seed', type=int, default=2000); p.add_argument('--tag', required=True)
p.add_argument('--form', default='c')   # tensor-train state: 'a' = reactant A, 'c' = product C (a = dye - c); the product is small, so carrying it directly keeps its relative error small
a = p.parse_args(); dev = 'cuda'; R = '/root/tnop/results'; os.makedirs(f'{R}/react', exist_ok=True)
N = a.N; L = int(math.log2(N)); dx = 2*math.pi/N; dt = 0.5; sig = 0.91; kappa = (sig*dx)**2/(2*dt); k = a.Da      # turnover time is one, so k = Damkohler number
D = '/root/tnop/data/decay/N256_test'; W = torch.tensor(np.load(f'{D}/w_{a.seed:05d}.npy')[::2]).to(dev); nu = 5e-4
if a.maps == 'dns': ETA = torch.tensor(np.load(f'{D}/map_{a.seed:05d}.npy')[:, :2]).to(dev)
else:
    cfg = json.load(open(f'{R}/{a.ckpt}.json'))['args']
    net = FlowMapNO(dt, cfg['Nc'], cfg['K'], cfg['width'] or 32, cfg['modes'] or 16).to(dev).eval(); net.load_state_dict(torch.load(f'{R}/{a.ckpt}.pt'))
def d0(X): return 0.5*(1+torch.tanh((1.2-torch.sqrt((X[:, 0]-math.pi)**2+(X[:, 1]-math.pi)**2))/(1.5*dx)))
def react(a_, d_):
    """exact solution of a' = -k a (a + s), s = 1 - 2d, over dt"""
    s = 1 - 2*d_; a_ = torch.maximum(a_, (-s).clamp_min(0)).clamp_min(0); x = k*s*dt
    phi = torch.where(x.abs() < 1e-6, torch.ones_like(x), torch.expm1(x)/torch.where(x.abs() < 1e-6, torch.ones_like(x), x))
    return a_/(torch.exp(x) + a_*k*dt*phi)
def pts_of(dg):
    ix, iy = xy_from_digits(dg); return torch.stack([ix, iy], 1).double()*dx
log = dict(args=vars(a), N=N, steps=[]); w = W[0:1].clone(); Jd = Ja = None; xs = torch.arange(N, device=dev, dtype=torch.float64)*dx
with torch.no_grad():
    if a.state == 'dense':
        dye = torch.cat([d0(torch.stack(torch.meshgrid(xs[b:b+256], xs, indexing='ij'), -1).reshape(-1, 2)).float() for b in range(0, N, 256)]).reshape(N, N); A = dye.clone()
    else:
        cd, Jd, _ = tt_cross_os(lambda dg: d0(pts_of(dg)), L, [a.rank]*(L-1), sweeps=2, dev=dev); cd = tt_round(cd, a.chi, a.eps); ca = None if a.form == 'c' else [c.clone() for c in cd]; Ja = None if a.form == 'c' else [j.clone() for j in Jd]
    for j in range(a.steps+1):
        if a.state == 'dense':
            rec = dict(step=j, t=j*dt, product=float((dye - A).double().mean()), a_mean=float(A.double().mean()), dye_mean=float(dye.double().mean()))
            if j % 4 == 0:
                rec['need_chi_a'] = max(tt_bonds(tt_svd(A - A.mean(), eps=0.03)[0]))
                np.save(f'{R}/react/{a.tag}_s{j}_a.npy', resample(A[None], min(N, 1024))[0].cpu().numpy().astype(np.float16)); np.save(f'{R}/react/{a.tag}_s{j}_c.npy', resample((dye-A)[None], min(N, 1024))[0].cpu().numpy().astype(np.float16))
                if N <= 4096: np.save(f'{R}/react/{a.tag}_s{j}_afull.npy', A.cpu().numpy().astype(np.float16))
        else:
            m = min(L, 10); dm = tt_coarse(cd, m); xm = torch.zeros_like(dm) if ca is None else tt_coarse(ca, m); am = dm - xm if a.form == 'c' else xm
            rec = dict(step=j, t=j*dt, product=float((dm - am).mean()), a_mean=float(am.mean()), dye_mean=float(dm.mean()), params=(0 if ca is None else tt_params(ca)) + tt_params(cd), chi_a=(0 if ca is None else max(tt_bonds(ca))), chi_d=max(tt_bonds(cd)))
            if j % 4 == 0:
                np.save(f'{R}/react/{a.tag}_s{j}_a.npy', am.cpu().numpy().astype(np.float16)); np.save(f'{R}/react/{a.tag}_s{j}_c.npy', (dm - am).cpu().numpy().astype(np.float16))
                if ca is not None: torch.save(dict(a=[c.cpu() for c in ca], d=[c.cpu() for c in cd], form=a.form), f'{R}/react/{a.tag}_s{j}_cores.pt')
        log['steps'].append(rec); print(json.dumps(rec), flush=True); json.dump(log, open(f'{R}/react_{a.tag}.json', 'w'))
        if j == a.steps: break
        if a.maps == 'dns':
            etas = [ETA[2*j+1], ETA[2*j]]; mapfun = lambda X: dns_backtrace(etas, X)
        else:
            V = net.velocities(w, torch.full((1,), nu, device=dev))[0]; mapfun = lambda X: backtrace(V, X, dt); w = net(w, torch.full((1,), nu, device=dev))
        torch.cuda.synchronize(); t0 = time.time(); torch.cuda.reset_peak_memory_stats()
        if a.state == 'dense':
            dd, ad = diffuse(dye[None], kappa*dt)[0], diffuse(A[None], kappa*dt)[0]; o1, o2 = [], []
            for b in range(0, N, 256):
                Xd = mapfun(torch.stack(torch.meshgrid(xs[b:b+256], xs, indexing='ij'), -1).reshape(-1, 2)).float()[None, :, None, :]
                dn = sample_periodic(dd[None, None], Xd, 'bicubic')[0, 0, :, 0]; an = sample_periodic(ad[None, None], Xd, 'bicubic')[0, 0, :, 0]
                o1.append(dn); o2.append(react(an.double(), dn.double()).float())
            dye = torch.cat(o1).reshape(N, N); A = torch.cat(o2).reshape(N, N)
        else:
            td = Transporter(cd, sig); ta = None if ca is None else Transporter(ca, sig)
            def fd(dg): return torch.cat([td.values(mapfun(pts_of(dg[b:b+262144]))) for b in range(0, dg.shape[0], 262144)])
            def fa(dg):
                out = []
                for b in range(0, dg.shape[0], 262144):
                    X = mapfun(pts_of(dg[b:b+262144])); dv_ = td.values(X); xv = torch.zeros_like(dv_) if ta is None else ta.values(X)
                    if a.form == 'c': av = dv_ - xv; out.append(xv + av.clamp_min(0) - react(av, dv_))      # product after the step
                    else: out.append(react(xv, dv_))
                return torch.cat(out)
            ca_new, Ja, n1 = tt_cross_os(fa, L, [a.rank]*(L-1), J=Ja, sweeps=1, dev=dev); cd_new, Jd, n2 = tt_cross_os(fd, L, [a.rank]*(L-1), J=Jd, sweeps=1, dev=dev)
            ca, cd = tt_round(ca_new, a.chi, a.eps), tt_round(cd_new, a.chi, a.eps); log['evals_per_step'] = n1 + n2
        torch.cuda.synchronize(); log.setdefault('sec', []).append(time.time()-t0); log.setdefault('peak_GB', []).append(torch.cuda.max_memory_allocated()/2**30)
json.dump(log, open(f'{R}/react_{a.tag}.json', 'w'))
