"""Displacement of the composed map along a rollout (the rule delta = tau u_> was
tested for one step from the true state; does it govern a simulation?). Third round: the unresolved velocity of a step is the mean of its
values at the two ends of the step, as in b2d_rule.py (it was that of the mean field), and its value at every frame is saved.
From the first frame of a simulation every supplier is rolled out for n steps on its own vorticity, and the backward map over the n steps
is composed from its stage velocities. Its root-mean-square distance from the composed map of the simulation is compared with the sum and
with the root of the sum of squares of tau u_> over the steps. The same is done with every step started from the true vorticity ('tf'),
which removes the feedback of the state. Also recorded: the error of the rolled-out vorticity and the inverse gradient length of the truth.
usage: python b2d_rollmap.py --tests N1024_kp6 N1024_kp24 --tag rollmap"""
import argparse, json, math, os, time, glob, numpy as np, torch
torch.set_num_threads(1)
from common import load_frames, rel_l2, wavenumbers, sample_periodic, diffuse
from models import FlowMapNO
from b2d_models import CoarseSolverPad
from transport import backtrace, dns_backtrace
p = argparse.ArgumentParser()
p.add_argument('--tag', required=True); p.add_argument('--tests', nargs='+', required=True); p.add_argument('--root', default='/root/tnop/data/decay'); p.add_argument('--Ncs', type=int, nargs='+', default=[32, 64, 128, 256])
p.add_argument('--stride', type=int, default=4); p.add_argument('--nroll', type=int, default=16); p.add_argument('--max_traj', type=int, default=4); p.add_argument('--ckpt', default='lagA'); p.add_argument('--out', default='/root/tnop/results/rule'); p.add_argument('--Ms', type=int, default=384)
a = p.parse_args(); dev = 'cuda'; torch.set_grad_enabled(False); os.makedirs(a.out, exist_ok=True); R = '/root/tnop/results'; F = f'{a.out}/{a.tag}.json'; out = {}
def ugt(w, Ncs):
    N = w.shape[-1]; kx, ky = wavenumbers(N, dev); k2 = kx**2 + ky**2; e = (torch.fft.fft2(w.double())/N**2).abs()**2; eu = torch.where(k2 > 0, e/k2.clamp_min(1e-12), torch.zeros_like(e)); km = torch.maximum(kx.abs(), ky.abs())
    return {Nc: math.sqrt(float(eu[km >= Nc/2].sum())) for Nc in Ncs}, math.sqrt(float((k2*e).sum())/float(e.sum())), math.sqrt(float(eu.sum()))
xm = torch.arange(a.Ms, device=dev, dtype=torch.float64)*(2*math.pi/a.Ms); XM = torch.stack(torch.meshgrid(xm, xm, indexing='ij'), -1).reshape(-1, 2)
for test in a.tests:
    meta = json.load(open(f'{a.root}/{test}/meta.json')); N, nu = meta['N'], meta['nu']; tau = meta['dt_save']*a.stride; st = a.stride
    data = load_frames(f'{a.root}/{test}', 1, a.max_traj, mmap=True); ntraj, T = data.shape[:2]; nr = min(a.nroll, (T - 1)//st); maps = [np.load(f, mmap_mode='r') for f in sorted(glob.glob(f'{a.root}/{test}/map_*.npy'))[:a.max_traj]]
    nets = {f'coarse{Nc}p': CoarseSolverPad(tau, Nc).to(dev).eval() for Nc in a.Ncs if Nc < N}
    if abs(tau - 0.5) < 1e-9 and a.ckpt:
        cfg = json.load(open(f'{R}/{a.ckpt}.json'))['args']; nets['operator'] = FlowMapNO(tau, cfg['Nc'], cfg['K'], cfg['width'] or 32, cfg['modes'] or 16).to(dev).eval(); nets['operator'].load_state_dict(torch.load(f'{R}/{a.ckpt}.pt'), strict=False)
    o = out.setdefault(test, dict(N=N, nu=nu, tau=tau, nroll=nr, kp=meta.get('kp'), slope=meta.get('slope'), kf=meta.get('kf'), runs={k: dict(delta=[], delta_tf=[], err=[], err_tf=[]) for k in nets}, sum1={str(Nc): [] for Nc in a.Ncs}, sum2={str(Nc): [] for Nc in a.Ncs}, kw=[])); t0 = time.time(); nuv = torch.full((1,), nu, device=dev)
    for i in range(ntraj):
        fr = [torch.tensor(np.ascontiguousarray(data[i, j*st])).to(dev)[None] for j in range(nr+1)]; eta = [torch.tensor(np.ascontiguousarray(maps[i][j*st:(j+1)*st, :2])).to(dev) for j in range(nr)]
        uf = [ugt(fr[j][0], a.Ncs) for j in range(nr+1)]; o['kw'].append([uf[j+1][1] for j in range(nr)]); o.setdefault('urms_frames', []).append([uf[j][2] for j in range(nr+1)])       # unresolved velocity at every frame (third round: the same definition as b2d_rule.py, the mean of the two ends of a step)
        for Nc in a.Ncs:
            o.setdefault('ug_frames', {}).setdefault(str(Nc), []).append([uf[j][0][Nc] for j in range(nr+1)]); u = np.array([0.5*(uf[j][0][Nc] + uf[j+1][0][Nc]) for j in range(nr)])
            o['sum1'][str(Nc)].append(list(np.cumsum(tau*u))); o['sum2'][str(Nc)].append(list(np.sqrt(np.cumsum((tau*u)**2))))
        Xd = []                                                                 # composed map of the simulation over n steps, n = 1..nr
        for n in range(1, nr+1):
            X = XM
            for k in range(n-1, -1, -1): X = dns_backtrace(list(reversed(eta[k])), X)
            Xd.append(X)
        for name, net in nets.items():
            for mode in ('own', 'tf'):
                w = fr[0]; Vs = []; er = []
                for j in range(nr):
                    wi = w if mode == 'own' else fr[j]; Vs.append(net.velocities(wi, nuv)[0].clone()); w = net(wi, nuv); er.append(float(rel_l2(w, fr[j+1])))
                dl = []
                for n in range(1, nr+1):
                    X = XM
                    for k in range(n-1, -1, -1): X = backtrace(Vs[k], X, tau)
                    dl.append(float(((X - Xd[n-1])**2).sum(1).mean().sqrt()))
                o['runs'][name]['delta' if mode == 'own' else 'delta_tf'].append(dl); o['runs'][name]['err' if mode == 'own' else 'err_tf'].append(er)
        json.dump(out, open(F, 'w'))
    m = lambda x: np.mean(x, 0)
    for name in nets:
        Nc = name[6:-1] if name.startswith('coarse') else '64'; d_ = m(o['runs'][name]['delta']); dt_ = m(o['runs'][name]['delta_tf']); s1 = m(o['sum1'][Nc]); s2 = m(o['sum2'][Nc])
        print(f"{test} {name}: delta own n=1,4,16: {d_[0]:.2e} {d_[3]:.2e} {d_[-1]:.2e} | teacher-forced {dt_[0]:.2e} {dt_[3]:.2e} {dt_[-1]:.2e} | sum {s1[0]:.2e} {s1[3]:.2e} {s1[-1]:.2e} | root-sum-square {s2[-1]:.2e} | err own {m(o['runs'][name]['err'])[-1]:.4f} [{time.time()-t0:.0f}s]", flush=True)
