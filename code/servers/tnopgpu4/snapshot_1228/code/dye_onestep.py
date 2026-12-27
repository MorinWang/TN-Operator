"""One step of a sharp field (the relation between displacement and error was tested on the
vorticity, whose gradient length hardly varies; the claim is about sharp fields).
The dye of mixing.py is moved on N x N points by the maps of the simulation to steps 4, 8 and 12. From each of these states one further
step is taken (i) with the map of the simulation and (ii) with the maps of solvers on Nc x Nc points, of the flow-map operator and of the
frozen velocity, each started from the true vorticity of that time. Recorded: the relative L2 difference between (ii) and (i), the
root-mean-square distance delta between the two maps, the inverse gradient length k_c of the dye and the first-order estimate
|| (map - map_sim) . grad c || / || c - mean ||.
usage: python dye_onestep.py --N 4096 --tag one_N4096"""
import argparse, json, math, time, os, numpy as np, torch
from common import *
from models import FlowMapNO
from b2d_models import CoarseSolverPad
from transport import backtrace, dns_backtrace
p = argparse.ArgumentParser()
p.add_argument('--N', type=int, required=True); p.add_argument('--tag', required=True); p.add_argument('--ckpt', default='lagA'); p.add_argument('--seed', type=int, default=2000)
p.add_argument('--Ncs', type=int, nargs='+', default=[16, 32, 64, 128]); p.add_argument('--at', type=int, nargs='+', default=[4, 8, 12]); p.add_argument('--out', default='/root/tnop/results/e2e')
a = p.parse_args(); dev = 'cuda'; R = '/root/tnop/results'; os.makedirs(a.out, exist_ok=True); torch.set_grad_enabled(False); torch.set_num_threads(1)
N = a.N; dx = 2*math.pi/N; dt = 0.5; sig = 0.91; kappa = (sig*dx)**2/(2*dt); nu = 5e-4; D = '/root/tnop/data/decay/N256_test'
W = torch.tensor(np.load(f'{D}/w_{a.seed:05d}.npy')[::2]).to(dev); ETA = torch.tensor(np.load(f'{D}/map_{a.seed:05d}.npy')[:, :2]).to(dev); nuv = torch.full((1,), nu, device=dev)
cfg = json.load(open(f'{R}/{a.ckpt}.json'))['args']; nets = {f'coarse{n}p': CoarseSolverPad(dt, n).to(dev).eval() for n in a.Ncs}
nets['operator'] = FlowMapNO(dt, cfg['Nc'], cfg['K'], cfg['width'] or 32, cfg['modes'] or 16).to(dev).eval(); nets['operator'].load_state_dict(torch.load(f'{R}/{a.ckpt}.pt'), strict=False)
nets['frozen'] = FlowMapNO(dt, 64, 4, learn=False).to(dev).eval()
xs = torch.arange(N, device=dev, dtype=torch.float64)*dx
def ic_fun(X): return 0.5*(1+torch.tanh((1.2-torch.sqrt((X[:, 0]-math.pi)**2+(X[:, 1]-math.pi)**2))/(1.5*dx)))
def rows(fun): return torch.cat([fun(torch.stack(torch.meshgrid(xs[b:b+256], xs, indexing='ij'), -1).reshape(-1, 2)).float() for b in range(0, N, 256)]).reshape(N, N)
def move(cd, mapfun): return rows(lambda Xb: sample_periodic(cd[None, None], mapfun(Xb).float()[None, :, None, :], 'bicubic')[0, 0, :, 0])
def grad2(c):                                                                   # squared gradient by centred differences, chunked in rows
    g = torch.zeros((), dtype=torch.float64, device=dev)
    for b in range(0, N, 1024):
        cc = c[b:b+1024].double(); up = c[(torch.arange(b, min(b+1024, N), device=dev)+1) % N].double(); dn = c[(torch.arange(b, min(b+1024, N), device=dev)-1) % N].double()
        g += (((up - dn)/(2*dx))**2).sum() + (((torch.roll(cc, -1, 1) - torch.roll(cc, 1, 1))/(2*dx))**2).sum()
    return float(g)
Ms = 512; xm = torch.arange(Ms, device=dev, dtype=torch.float64)*(2*math.pi/Ms); XM = torch.stack(torch.meshgrid(xm, xm, indexing='ij'), -1).reshape(-1, 2)
log = dict(args=vars(a), N=N, kappa=kappa, res=[]); c = rows(ic_fun); t0 = time.time()
for j in range(max(a.at)+1):
    etas = [ETA[2*j+1], ETA[2*j]]; cd = diffuse(c[None], kappa*dt)[0]; ref = move(cd, lambda X: dns_backtrace(etas, X))
    if j in a.at:
        nrm = float(torch.linalg.vector_norm((ref - ref.mean()).double())); kc = math.sqrt(grad2(ref))/nrm; Xd = dns_backtrace(etas, XM); rec = dict(step=j, t=j*dt, kc=kc, tv=float(((torch.roll(ref, -1, 0)-ref).abs() + (torch.roll(ref, -1, 1)-ref).abs()).sum()), models={})
        for m, net in nets.items():
            V = net.velocities(W[j:j+1], nuv)[0]; cm = move(cd, lambda X: backtrace(V, X, dt)); dd = backtrace(V, XM, dt) - Xd
            rec['models'][m] = dict(err=float(torch.linalg.vector_norm((cm - ref).double()))/nrm, delta=float((dd**2).sum(1).mean().sqrt()), shift_cells=float(((cm > 0.5) != (ref > 0.5)).sum())/rec['tv']); del cm
        rec['sec'] = time.time() - t0; log['res'].append(rec); print(json.dumps(rec), flush=True); json.dump(log, open(f'{a.out}/{a.tag}.json', 'w'))
    c = ref; del cd
