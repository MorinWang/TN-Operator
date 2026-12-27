"""Equal cost: a coarse flow map with pull-back against a direct solver on a coarser grid.
Truth: a simulation on N x N points (gen_decay.py, frames every half time unit). Two ways to predict its frames from frame 0:
  map    : the map of a pseudo-spectral solver on Nc x Nc points (or of the flow-map operator) moves the N x N vorticity,
           16 steps of half a time unit, rolled out on its own prediction
  direct : the same pseudo-spectral scheme as the truth on Nd x Nd points, started from frame 0 truncated to that grid,
           then padded with zeros to N x N. Two viscosities: that of the truth, and one scaled to the grid (nu0 (256/Nd)^2).
For both: relative L2 error of the vorticity on N x N points and of its low-pass (|k| < 32) at every frame, and the wall
time on the GPU (warm-up excluded, metrics excluded).
usage: python b2d_equalcost.py --truth N4096_truth --tag eq_N4096"""
import argparse, json, math, os, time, numpy as np, torch
torch.set_num_threads(1)
from common import load_frames, rel_l2, resample, resample_hat
from models import FlowMapNO
from b2d_models import CoarseSolverPad
p = argparse.ArgumentParser()
p.add_argument('--truth', required=True); p.add_argument('--tag', required=True); p.add_argument('--root', default='/root/tnop/data/decay'); p.add_argument('--stride', type=int, default=1)
p.add_argument('--Ncs', type=int, nargs='+', default=[32, 64, 128, 256, 512]); p.add_argument('--Nds', type=int, nargs='+', default=[128, 256, 512, 1024, 2048])
p.add_argument('--ckpt', default='lagA'); p.add_argument('--max_traj', type=int, default=2); p.add_argument('--out', default='/root/tnop/results/rule'); p.add_argument('--cfl', type=float, default=0.5)
a = p.parse_args(); dev = 'cuda'; torch.set_grad_enabled(False); os.makedirs(a.out, exist_ok=True); R = '/root/tnop/results'; F = f'{a.out}/{a.tag}.json'
meta = json.load(open(f'{a.root}/{a.truth}/meta.json')); N, nu = meta['N'], meta['nu']; dt = meta['dt_save']*a.stride
data = load_frames(f'{a.root}/{a.truth}', a.stride, a.max_traj, mmap=True); ntraj, T = data.shape[:2]; nr = min(16, T-1)
lp = lambda x: resample(x, 64); out = dict(N=N, nu=nu, dt=dt, ntraj=ntraj, map={}, direct={})
def errs(pr, g): return float(rel_l2(pr, g)), float(rel_l2(lp(pr), lp(g)))
# ---- map + pull-back
nets = {f'coarse{Nc}p': CoarseSolverPad(dt, Nc).to(dev).eval() for Nc in a.Ncs if Nc < N}
nets.update({f'coarse{Nc}pK4': CoarseSolverPad(dt, Nc, K=4, sub=1).to(dev).eval() for Nc in a.Ncs if Nc < N})        # the same solver with four stages and the fewest Runge-Kutta steps its stability allows
if abs(dt - 0.5) < 1e-9 and a.ckpt:
    cfg = json.load(open(f'{R}/{a.ckpt}.json'))['args']; net = FlowMapNO(dt, cfg['Nc'], cfg['K'], cfg['width'] or 32, cfg['modes'] or 16).to(dev).eval()
    net.load_state_dict(torch.load(f'{R}/{a.ckpt}.pt'), strict=False); nets['operator'] = net
nuv = torch.full((1,), nu, device=dev)
for name, net in nets.items():
    r = dict(err=[], err_lp=[], sec=[])
    for i in range(ntraj):
        w0 = torch.tensor(np.ascontiguousarray(data[i, 0])).to(dev)[None]; net(w0, nuv); torch.cuda.synchronize(); t0 = time.time(); w = w0
        for j in range(nr): w = net(w, nuv)
        torch.cuda.synchronize(); r['sec'].append(time.time() - t0); torch.cuda.synchronize(); t0 = time.time()
        for j in range(nr): net.velocities(w0, nuv)
        torch.cuda.synchronize(); r.setdefault('sec_map', []).append(time.time() - t0); w = w0; e, el = [], []
        for j in range(1, nr+1):
            w = net(w, nuv); x, y = errs(w, torch.tensor(np.ascontiguousarray(data[i, j])).to(dev)[None]); e.append(x); el.append(y)
        r['err'].append(e); r['err_lp'].append(el)
    out['map'][name] = r; json.dump(out, open(F, 'w'))
    print(f"map {name}: {np.mean(r['sec']):.2f} s for {nr} steps | error at steps 1, 4, 16: {np.mean(r['err'], 0)[[0, 3, nr-1]].round(4)} | low-pass {np.mean(r['err_lp'], 0)[[0, 3, nr-1]].round(4)}", flush=True)
# ---- direct solver on Nd points
def solver(Nd, nud, damp=None):
    k = torch.fft.fftfreq(Nd, 1.0/Nd, device=dev); kx, ky = torch.meshgrid(k, k, indexing='ij'); k2 = kx**2 + ky**2; k2i = torch.where(k2 == 0, torch.zeros_like(k2), 1.0/k2.clamp_min(1e-12))
    mask = ((kx.abs() < Nd/3) & (ky.abs() < Nd/3)).to(torch.complex64); ikx, iky = (1j*kx).to(torch.complex64), (1j*ky).to(torch.complex64); fft, ifft = torch.fft.fft2, torch.fft.ifft2
    def rhs(wh):
        psi = wh*k2i; return -fft(ifft(iky*psi).real*ifft(ikx*wh).real + ifft(-ikx*psi).real*ifft(iky*wh).real)*mask
    def advance(wh, Tt):
        psi = wh*k2i; um = float(torch.sqrt(ifft(iky*psi).real**2 + ifft(ikx*psi).real**2).amax()); h = a.cfl*(2*math.pi/Nd)/max(um, 1e-3); n = max(1, int(math.ceil(Tt/h))); h = Tt/n
        rate = nud*k2 if damp is None else nud*k2 + damp[0]*float(ifft(wh).real.std())*(k2/(Nd/2)**2)**damp[1]             # spectral eddy damping c w_rms (|k|/k_max)^(2p), as in CoarseSolverEddy
        E = torch.exp(-rate*h/2).to(torch.complex64); E2 = E*E
        for _ in range(n):
            a1 = rhs(wh); a2 = rhs(E*(wh+0.5*h*a1)); a3 = rhs(E*wh+0.5*h*a2); a4 = rhs(E2*wh+h*E*a3); wh = E2*wh + h/6*(E2*a1 + 2*E*(a2+a3) + a4)
        return wh, n
    return advance, mask
for Nd in a.Nds:
    if Nd >= N: continue
    for kind, nud, damp in (('nu', nu, None), ('nugrid', 5e-4*(256.0/Nd)**2, None), ('damp', nu, (3.0, 2))):
        r = dict(err=[], err_lp=[], sec=[], steps=[], nu=nud); advance, mask = solver(Nd, nud, damp)
        for i in range(ntraj):
            w0 = torch.tensor(np.ascontiguousarray(data[i, 0])).to(dev)[None]; wh = resample_hat(torch.fft.fft2(w0), Nd).to(torch.complex64)*mask
            advance(wh.clone(), 0.01*dt); torch.cuda.synchronize(); e, el, sec, ns = [], [], 0.0, 0
            for j in range(1, nr+1):
                torch.cuda.synchronize(); t0 = time.time(); wh, n = advance(wh, dt); torch.cuda.synchronize(); sec += time.time() - t0; ns += n
                x, y = errs(torch.fft.ifft2(resample_hat(wh, N)).real, torch.tensor(np.ascontiguousarray(data[i, j])).to(dev)[None]); e.append(x); el.append(y)
            r['err'].append(e); r['err_lp'].append(el); r['sec'].append(sec); r['steps'].append(ns)
        out['direct'][f'{Nd}_{kind}'] = r; json.dump(out, open(F, 'w'))
        print(f"direct {Nd} {kind} (nu {nud:.2e}): {np.mean(r['sec']):.2f} s, {int(np.mean(r['steps']))} steps | error at frames 1, 4, 16: {np.mean(r['err'], 0)[[0, 3, nr-1]].round(4)} | low-pass {np.mean(r['err_lp'], 0)[[0, 3, nr-1]].round(4)}", flush=True)
# ---- floor of a field on Nd points: the truth itself truncated to that grid
out['trunc'] = {}
for Nd in a.Nds:
    if Nd >= N: continue
    e = [[float(rel_l2(resample(resample(g, Nd), N), g)) for g in [torch.tensor(np.ascontiguousarray(data[i, j])).to(dev)[None] for j in (1, 4, nr)]] for i in range(ntraj)]
    out['trunc'][str(Nd)] = e; print(f'truth truncated to {Nd}: error at frames 1, 4, 16: {np.mean(e, 0).round(4)}', flush=True)
json.dump(out, open(F, 'w'))
