"""End-to-end error of the stirred dye against the resolution of the dye (the error of the
coarse map is a displacement fixed in physical units, so it should count for more cells on a finer dye).
The dye of mixing.py is moved on the full N x N grid by the maps of the simulation (reference) and by the maps of the
flow-map operator, of a 64 x 64 solver and of the frozen coarse velocity, each rolled out on its own vorticity with no
simulation in the loop. Every 4 steps: relative L2 difference from the reference, the displacement of the front in cells
(cells on different sides of one half, divided by the front length, as in analyze_mix.py) and in units of the box.
usage: python dye_e2e.py --N 4096 --tag e2e_N4096"""
import argparse, json, math, time, os, numpy as np, torch
from common import *
from models import FlowMapNO, CoarseSolverMap
from transport import backtrace, dns_backtrace
p = argparse.ArgumentParser()
p.add_argument('--N', type=int, required=True); p.add_argument('--tag', required=True); p.add_argument('--ckpt', default='lagA'); p.add_argument('--seed', type=int, default=2000)
p.add_argument('--steps', type=int, default=16); p.add_argument('--out', default='/root/tnop/results/e2e'); p.add_argument('--data', default='/root/tnop/data/decay/N256_test'); p.add_argument('--models', nargs='+', default=['operator', 'coarse64', 'frozen'])
a = p.parse_args(); dev = 'cuda'; R = '/root/tnop/results'; os.makedirs(a.out, exist_ok=True); torch.set_grad_enabled(False); torch.set_num_threads(1)
N = a.N; dx = 2*math.pi/N; dt = 0.5; sig = 0.91; kappa = (sig*dx)**2/(2*dt); nu = 5e-4; D = a.data
W = torch.tensor(np.load(f'{D}/w_{a.seed:05d}.npy')[::2]).to(dev); ETA = torch.tensor(np.load(f'{D}/map_{a.seed:05d}.npy')[:, :2]).to(dev)
cfg = json.load(open(f'{R}/{a.ckpt}.json'))['args']; nets = {}
for m in a.models:
    if m == 'operator': nets[m] = FlowMapNO(dt, cfg['Nc'], cfg['K'], cfg['width'] or 32, cfg['modes'] or 16).to(dev).eval(); nets[m].load_state_dict(torch.load(f'{R}/{a.ckpt}.pt'), strict=False)
    elif m == 'frozen': nets[m] = FlowMapNO(dt, 64, 4, learn=False).to(dev).eval()
    elif m.endswith('p'): from b2d_models import CoarseSolverPad; nets[m] = CoarseSolverPad(dt, int(m[6:-1])).to(dev).eval()
    else: nets[m] = CoarseSolverMap(dt, int(m[6:])).to(dev).eval()
xs = torch.arange(N, device=dev, dtype=torch.float64)*dx
def ic_fun(X): return 0.5*(1+torch.tanh((1.2-torch.sqrt((X[:, 0]-math.pi)**2+(X[:, 1]-math.pi)**2))/(1.5*dx)))
def rows(fun): return torch.cat([fun(torch.stack(torch.meshgrid(xs[b:b+256], xs, indexing='ij'), -1).reshape(-1, 2)).float() for b in range(0, N, 256)]).reshape(N, N)
def move(c, mapfun):
    cd = diffuse(c[None], kappa*dt)[0]; return rows(lambda Xb: sample_periodic(cd[None, None], mapfun(Xb).float()[None, :, None, :], 'bicubic')[0, 0, :, 0])
def tv_of(b): return float(((torch.roll(b, -1, 0)-b).abs() + (torch.roll(b, -1, 1)-b).abs()).sum())
log = dict(args=vars(a), N=N, kappa=kappa, Sc=nu/kappa, steps=[]); ref = rows(ic_fun); C = {m: ref.clone() for m in nets}; w = {m: W[0:1].clone() for m in nets}; nuv = torch.full((1,), nu, device=dev); t0 = time.time()
for j in range(a.steps+1):
    if j % 4 == 0:
        tv = tv_of(ref); rec = dict(step=j, t=j*dt, tv=tv, front_cells=tv/(4/math.pi), var=float(ref.var()))
        for m in nets:
            mis = float(((C[m] > 0.5) != (ref > 0.5)).sum()); sh = mis/max(tv, 1.0)
            rec[m] = dict(rel_l2=float(torch.linalg.vector_norm(C[m]-ref)/torch.linalg.vector_norm(ref-ref.mean())), shift_cells=sh, shift_box=sh/N, mismatch_frac=mis/N**2, w_err=float(rel_l2(w[m], W[j:j+1])), tv=tv_of(C[m]), var=float(C[m].var()))
        rec['sec'] = time.time()-t0; log['steps'].append(rec); print(json.dumps(rec), flush=True); json.dump(log, open(f'{a.out}/{a.tag}.json', 'w'))
    if j == a.steps: break
    etas = [ETA[2*j+1], ETA[2*j]]; ref = move(ref, lambda X: dns_backtrace(etas, X))
    for m, net in nets.items():
        V = net.velocities(w[m], nuv)[0]; C[m] = move(C[m], lambda X: backtrace(V, X, dt)); w[m] = net(w[m], nuv)
