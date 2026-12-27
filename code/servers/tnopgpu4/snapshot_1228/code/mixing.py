"""Dye mixing by decaying 2D turbulence at very high Schmidt number.
The flow is a 256^2 simulation (viscosity 5e-4). The dye has a front about three cells wide on an N x N grid
and a diffusivity that scales as N^-2 (diffusion length 0.91 cells per step), so the Schmidt number is (N/256)^2.
maps:  dns  = backward maps integrated inside the DNS (reference flow)
       lag  = learned flow-map operator, rolled out on its own vorticity prediction (no DNS in the loop)
       lag0 = same construction without learning (frozen coarse velocity)
state: dense = N x N array on the GPU;  qtt = tensor train moved by cross interpolation (never forms the grid)
usage: python mixing.py --N 4096 --maps lag --state qtt --rank 128 --tag NAME"""
import argparse, json, math, time, os, numpy as np, torch
from qtt import *
from common import *
from models import FlowMapNO, CoarseSolverMap
from transport import transport_step, backtrace, dns_backtrace, Transporter
p = argparse.ArgumentParser()
p.add_argument('--N', type=int, required=True); p.add_argument('--maps', default='lag'); p.add_argument('--state', default='dense')
p.add_argument('--rank', type=int, default=128); p.add_argument('--steps', type=int, default=16); p.add_argument('--ckpt', default='lag_Nc64_K4')
p.add_argument('--seed', type=int, default=2000); p.add_argument('--tag', required=True); p.add_argument('--sweeps', type=int, default=1)
p.add_argument('--chi', type=int, default=None); p.add_argument('--scheme', default='os'); p.add_argument('--eps', type=float, default=None); p.add_argument('--zoom', type=int, default=512); p.add_argument('--over', type=float, default=2.0, help='rows sampled per column in the least-squares form (1 = square, truncated pseudo-inverse)'); p.add_argument('--ic', default='disk')
a = p.parse_args(); dev = 'cuda'; R = '/root/tnop/results'; os.makedirs(f'{R}/mix', exist_ok=True)
N = a.N; L = int(math.log2(N)); dx = 2*math.pi/N; dt = 0.5; sig = 0.91; kappa = (sig*dx)**2/(2*dt)
D = '/root/tnop/data/decay/N256_test'; W = torch.tensor(np.load(f'{D}/w_{a.seed:05d}.npy')[::2]).to(dev); nu = 5e-4
if a.maps == 'dns': ETA = torch.tensor(np.load(f'{D}/map_{a.seed:05d}.npy')[:, :2]).to(dev)       # (32,2,256,256) quarter-step maps
elif a.maps.startswith('coarse'): net = CoarseSolverMap(dt, int(a.maps[6:])).to(dev).eval()
else:
    cfg = json.load(open(f'{R}/{a.ckpt}.json'))['args']
    net = FlowMapNO(dt, cfg['Nc'], cfg['K'], cfg['width'] or 32, cfg['modes'] or 16, learn=(a.maps == 'lag')).to(dev).eval()
    if a.maps == 'lag': net.load_state_dict(torch.load(f'{R}/{a.ckpt}.pt'), strict=False)
def ic_fun(X):   # X (M,2) float64
    if a.ic == 'disk': return 0.5*(1+torch.tanh((1.2-torch.sqrt((X[:, 0]-math.pi)**2+(X[:, 1]-math.pi)**2))/(1.5*dx)))
    return 0.5*(1+torch.tanh(torch.sin(2*X[:, 1])/(2*1.5*dx)))      # 'stripes': four horizontal fronts
def pts_of(dg):
    ix, iy = xy_from_digits(dg); return torch.stack([ix, iy], 1).double()*dx
log = dict(args=vars(a), N=N, kappa=kappa, Sc=nu/kappa, steps=[]); w = W[0:1].clone()
with torch.no_grad():
    if a.state == 'dense':
        xs = torch.arange(N, device=dev, dtype=torch.float64)*dx; c = torch.cat([ic_fun(torch.stack(torch.meshgrid(xs[b:b+256], xs, indexing='ij'), -1).reshape(-1, 2)).float() for b in range(0, N, 256)]).reshape(N, N)
    else:
        t0 = time.time(); cores, J, nev = tt_cross_os(lambda dg: ic_fun(pts_of(dg)), L, [a.rank]*(L-1), sweeps=2, dev=dev); cores = tt_round(cores, a.chi or a.rank, a.eps)
        print(f'initial condition by cross interpolation: {nev} evaluations ({nev/N**2:.2e} N^2), {time.time()-t0:.0f}s', flush=True)
    for j in range(a.steps+1):
        # ---- record
        rec = dict(step=j, t=j*dt)
        if a.state == 'dense':
            rec.update(mean=float(c.mean()), var=float(c.var()), tv=float(((torch.roll(c, -1, 0)-c).abs() + (torch.roll(c, -1, 1)-c).abs()).sum()))
            if j % 4 == 0:
                for eps in (0.1, 0.03):
                    cc, _ = tt_svd(c - c.mean(), eps=eps); rec[f'qtt_params_{eps}'] = tt_params(cc); rec[f'qtt_chi_{eps}'] = max(tt_bonds(cc))
                np.save(f'{R}/mix/{a.tag}_s{j}_lo.npy', resample(c[None], min(N, 1024))[0].cpu().numpy().astype(np.float16))
                z = a.zoom; x0 = int(0.62*N); y0 = int(0.38*N); np.save(f'{R}/mix/{a.tag}_s{j}_zoom.npy', c[x0:x0+z, y0:y0+z].cpu().numpy().astype(np.float16))
            if j % 4 == 0 and N <= 4096: np.save(f'{R}/mix/{a.tag}_s{j}_full.npy', c.cpu().numpy().astype(np.float16))
        else:
            cm = tt_coarse(cores, min(L, 10)); rec.update(mean=float(cm.mean()), params=tt_params(cores), chi=max(tt_bonds(cores)), bonds=tt_bonds(cores), bytes=4*tt_params(cores))
            if j % 4 == 0:
                np.save(f'{R}/mix/{a.tag}_s{j}_lo.npy', cm.cpu().numpy().astype(np.float16))
                z = a.zoom; x0 = int(0.62*N); y0 = int(0.38*N); np.save(f'{R}/mix/{a.tag}_s{j}_zoom.npy', tt_window(cores, x0, y0, z).cpu().numpy().astype(np.float16))
                if N <= 4096: np.save(f'{R}/mix/{a.tag}_s{j}_full.npy', tt_dense(cores).cpu().numpy().astype(np.float16))
                torch.save([c_.cpu() for c_ in cores], f'{R}/mix/{a.tag}_s{j}_cores.pt')
        log['steps'].append(rec); print(json.dumps(rec), flush=True); json.dump(log, open(f'{R}/mix_{a.tag}.json', 'w'))
        if j == a.steps: break
        # ---- flow map of this step
        if a.maps == 'dns':
            etas = [ETA[2*j+1], ETA[2*j]]; mapfun = lambda X: dns_backtrace(etas, X)
        else:
            V = net.velocities(w, torch.full((1,), nu, device=dev))[0]; mapfun = lambda X: backtrace(V, X, dt); w = net(w, torch.full((1,), nu, device=dev))
        # ---- move the dye
        torch.cuda.synchronize(); t0 = time.time(); torch.cuda.reset_peak_memory_stats()
        if a.state == 'dense':
            cd = diffuse(c[None], kappa*dt)[0]; out = []
            xs = torch.arange(N, device=dev, dtype=torch.float64)*dx
            for b in range(0, N, 256):
                Xb = torch.stack(torch.meshgrid(xs[b:b+256], xs, indexing='ij'), -1).reshape(-1, 2)
                out.append(sample_periodic(cd[None, None], mapfun(Xb).float()[None, :, None, :], 'bicubic')[0, 0, :, 0])
            c = torch.cat(out).reshape(N, N)
        else:
            cores, J, nev = transport_step(cores, mapfun, sig, a.rank, J=J, sweeps=a.sweeps, chi=a.chi, scheme=a.scheme, eps=a.eps, over=a.over); log['evals_per_step'] = nev
        torch.cuda.synchronize(); log.setdefault('sec', []).append(time.time()-t0); log.setdefault('peak_GB', []).append(torch.cuda.max_memory_allocated()/2**30)
json.dump(log, open(f'{R}/mix_{a.tag}.json', 'w'))
