"""Dye transport on an N x N grid (dense state) by the flow maps of several models, for all test flows and three dye shapes.
Same physics as mixing.py: the flow is the 256^2 decaying turbulence (viscosity 5e-4), the dye front is about three cells
wide, the dye diffuses 0.91 cells per step, one step is 0.5 time units, 16 steps.
   dns        backward maps integrated inside the DNS (reference)
   NAME       a flow-map operator trained by b2d_train.py, rolled out on its own 256^2 vorticity (no DNS in the loop)
   coarse64   pseudo-spectral solver on the coarse grid, same roll-out (coarse64p: padding rule; coarse64e: with the
              fitted eddy damping);  lag0 = frozen coarse velocity
Front displacement (cells) = area where a dye field and the reference lie on different sides of 0.5, divided by the
interface length of the reference (total variation), as in analyze_mix.py.
usage: python b2d_mixing.py --N 4096 --models lag_Nc64_K4_s0 coarse64 coarse128 lag0 --tag dye_N4096"""
import argparse, json, math, os, time, numpy as np, torch
torch.set_num_threads(1)
from common import diffuse, sample_periodic, grid_points
from models import FlowMapNO, CoarseSolverMap
from transport import backtrace, dns_backtrace
from b2d_models import build_model, CoarseSolverPad, CoarseSolverEddy
p = argparse.ArgumentParser()
p.add_argument('--N', type=int, default=4096); p.add_argument('--models', nargs='+', required=True); p.add_argument('--tag', required=True)
p.add_argument('--seeds', type=int, nargs='+', default=list(range(2000, 2008))); p.add_argument('--ics', nargs='+', default=['disk', 'stripes', 'blobs'])
p.add_argument('--steps', type=int, default=16); p.add_argument('--out', default='/root/tnop/results/b2d'); p.add_argument('--snap', default='lag_Nc64_K4_s0')
a = p.parse_args(); dev = 'cuda'; R = a.out; N = a.N; dx = 2*math.pi/N; dt = 0.5; sig = 0.91; kappa = (sig*dx)**2/(2*dt); nu = 5e-4
D = '/root/tnop/data/decay/N256_test'; nuv = torch.full((1,), nu, device=dev); F = f'{R}/{a.tag}.json'
def build(name):
    if name.startswith('lag0'): return FlowMapNO(dt, 64, 4, learn=False).to(dev).eval()
    if name.startswith('coarse') and name.endswith('e'): q = json.load(open(f'{R}/eddy_tune.json'))['decay/' + name[6:-1]]; return CoarseSolverEddy(dt, int(name[6:-1]), q['c'], q['p']).to(dev).eval()
    if name.startswith('coarse'): return (CoarseSolverPad(dt, int(name[6:-1])) if name.endswith('p') else CoarseSolverMap(dt, int(name[6:]))).to(dev).eval()
    lg = json.load(open(f'{R}/{name}.json')); net = build_model(lg['args'], dt); net.load_state_dict(torch.load(f'{R}/{name}.pt', map_location='cpu')); return net.to(dev).eval()
g = torch.Generator().manual_seed(7); BL = [(float(2*math.pi*torch.rand(1, generator=g)), float(2*math.pi*torch.rand(1, generator=g)), float(0.3+0.4*torch.rand(1, generator=g))) for _ in range(6)]
def ic_fun(X, ic):   # X (M,2) float64
    if ic == 'disk': return 0.5*(1+torch.tanh((1.2-torch.sqrt((X[:, 0]-math.pi)**2+(X[:, 1]-math.pi)**2))/(1.5*dx)))
    if ic == 'stripes': return 0.5*(1+torch.tanh(torch.sin(2*X[:, 1])/(2*1.5*dx)))            # four horizontal fronts
    d = torch.stack([r - torch.sqrt((torch.remainder(X[:, 0]-x0+math.pi, 2*math.pi)-math.pi)**2 + (torch.remainder(X[:, 1]-y0+math.pi, 2*math.pi)-math.pi)**2) for x0, y0, r in BL]).amax(0)
    return 0.5*(1+torch.tanh(d/(1.5*dx)))                                                    # 'blobs': six discs of radius 0.3-0.7 (periodic)
def move(c, mapfun):
    cd = diffuse(c[None], kappa*dt)[0]; out = []
    for b in range(0, N, 512):
        Xb = grid_points(N, dev)[0][b:b+512].reshape(-1, 2).double()
        out.append(sample_periodic(cd[None, None], mapfun(Xb).float()[None, :, None, :], 'bicubic')[0, 0, :, 0])
    return torch.cat(out).reshape(N, N)
def cmp(x, y):
    tv = float(((torch.roll(y, -1, 0)-y).abs() + (torch.roll(y, -1, 1)-y).abs()).sum())
    return float(((x > 0.5) != (y > 0.5)).sum())/max(tv, 1.0), float(torch.linalg.norm(x-y)/torch.linalg.norm(y-y.mean())), tv
log = json.load(open(F)) if os.path.exists(F) else dict(args=vars(a), N=N, kappa=kappa, Sc=nu/kappa, blobs=BL, rec_steps=[s for s in range(1, a.steps+1) if s % 2 == 0], flows={})
nets = {m: build(m) for m in a.models}; rs = log['rec_steps']
with torch.no_grad():
    for seed in a.seeds:
        if str(seed) in log['flows']: continue
        t0 = time.time(); W = torch.tensor(np.load(f'{D}/w_{seed:05d}.npy')[::2]).to(dev); ETA = torch.tensor(np.load(f'{D}/map_{seed:05d}.npy')[:, :2]).to(dev)
        Vs = {}; werr = {}
        for m, net in nets.items():          # roll every model out on its own vorticity and keep the stage velocities of each step
            w = W[0:1].clone(); Vs[m] = []
            for j in range(a.steps): Vs[m].append(net.velocities(w, nuv)[0].clone()); w = net(w, nuv)
            werr[m] = float(torch.linalg.norm(w[0]-W[a.steps])/torch.linalg.norm(W[a.steps]))
        fl = dict(vort_err_end=werr, ics={})
        for ic in a.ics:
            Xg = grid_points(N, dev)[0].reshape(-1, 2).double(); c0 = torch.cat([ic_fun(Xg[b:b+2**22], ic) for b in range(0, N*N, 2**22)]).reshape(N, N).float(); del Xg
            C = {m: c0.clone() for m in a.models}; ref = c0.clone(); r = dict(tv=[], shift={m: [] for m in a.models}, rel_l2={m: [] for m in a.models})
            for j in range(a.steps):
                etas = [ETA[2*j+1], ETA[2*j]]; ref = move(ref, lambda X: dns_backtrace(etas, X))
                for m in a.models: V = Vs[m][j]; C[m] = move(C[m], lambda X: backtrace(V, X, dt))
                if j+1 in rs:
                    for m in a.models:
                        s, e, tv = cmp(C[m], ref); r['shift'][m].append(s); r['rel_l2'][m].append(e)
                    r['tv'].append(tv)
            if seed == a.seeds[0] and ic == 'disk':                      # small crops for the figure
                z = 512; x0 = int(0.62*N); y0 = int(0.38*N); os.makedirs(f'{R}/dye', exist_ok=True)
                for m, c in [('dns', ref)] + [(m, C[m]) for m in a.models if m in (a.snap, 'coarse64', 'coarse64p', 'lag0')]:
                    np.save(f'{R}/dye/{a.tag}_{m}_zoom.npy', c[x0:x0+z, y0:y0+z].cpu().numpy().astype(np.float16))
                    np.save(f'{R}/dye/{a.tag}_{m}_lo.npy', torch.nn.functional.avg_pool2d(c[None, None], N//512)[0, 0].cpu().numpy().astype(np.float16))
            fl['ics'][ic] = r; del C, ref
            print(f'flow {seed} {ic}: front shift at the end (cells) ' + ' '.join(f"{m}={r['shift'][m][-1]:.2f}" for m in a.models) + f' | interface {r["tv"][-1]:.3g} cells [{time.time()-t0:.0f}s]', flush=True)
        log['flows'][str(seed)] = fl; json.dump(log, open(F + '.tmp', 'w')); os.replace(F + '.tmp', F)
