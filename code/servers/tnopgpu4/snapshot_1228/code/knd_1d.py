"""Vlasov-Poisson with one space and one velocity dimension on a Fourier grid, vectorised (an independent truth for the comparison of state and field history, a grid that resolves the distribution, not a reading).
Same physics, box, initial condition, splitting and field as knd_spectral.py --d 1 (Strang: half drift, kick with the field of the
density modes |m| <= Kc after the half drift, half drift; every substep exact in Fourier space), in float64, with nx points in x and
nv points in v. Saves the density modes of every step (--hist 1) and the distribution at the save steps, subsampled to at most 512 x 512
points (the grid nodes of coarser runs are a subset).
usage: python knd_1d.py --tag ts_d1_N4096 --nx 4096 --nv 4096 --dt 0.05 --steps 1400 --save_every 40 --hist 1"""
import argparse, json, math, os, time, numpy as np, torch
p = argparse.ArgumentParser()
p.add_argument('--tag', required=True); p.add_argument('--nx', type=int, default=4096); p.add_argument('--nv', type=int, default=4096)
p.add_argument('--alpha', type=float, default=1e-3); p.add_argument('--k', type=float, default=0.2); p.add_argument('--v0', type=float, default=2.4); p.add_argument('--vmax', type=float, default=7.0)
p.add_argument('--dt', type=float, default=0.05); p.add_argument('--steps', type=int, default=1400); p.add_argument('--Kc', type=int, default=8); p.add_argument('--save_every', type=int, default=40)
p.add_argument('--hist', type=int, default=1); p.add_argument('--out', default='/root/tnop/results/knd_h'); p.add_argument('--full', type=int, default=0, help='1: also save the full array at the save steps')
a = p.parse_args(); dev = 'cuda'; torch.set_grad_enabled(False); t_start = time.time(); torch.set_num_threads(1)
nx, nv = a.nx, a.nv; k0 = a.k; Lx = 2*math.pi/k0; vmax = a.vmax; hx = Lx/nx; dv = 2*vmax/nv; dt = a.dt; Kc = a.Kc; R = a.out
os.makedirs(f'{R}/slices', exist_ok=True); os.makedirs(f'{R}/hist', exist_ok=True)
xs = torch.arange(nx, device=dev, dtype=torch.float64)*hx; vs = -vmax + torch.arange(nv, device=dev, dtype=torch.float64)*dv
kx = 2*math.pi*torch.fft.fftfreq(nx, d=hx, dtype=torch.float64).to(dev); kv = 2*math.pi*torch.fft.fftfreq(nv, d=dv, dtype=torch.float64).to(dev)
mi = torch.round(torch.fft.fftfreq(nx, dtype=torch.float64)*nx).long().to(dev); keep = (mi.abs() <= Kc) & (mi != 0); invk2 = torch.where(keep, 1/(kx**2).clamp_min(1e-300), torch.zeros_like(kx))
mm = torch.arange(-Kc, Kc+1, device=dev); hidx = mm % nx; H = []
f = (2*math.pi)**-0.5*0.5*(torch.exp(-(vs[None, :]-a.v0)**2/2) + torch.exp(-(vs[None, :]+a.v0)**2/2))*(1 + a.alpha*torch.cos(k0*xs[:, None]))
def modes(f): return torch.fft.fft(f.sum(1)*dv)/nx
def field(rh):
    Eh = 1j*kx*rh*invk2; return (torch.fft.ifft(Eh)*nx).real, float(0.5*Lx*(Eh.abs()**2).sum())
def drift(f, h): return torch.fft.ifft(torch.fft.fft(f, dim=0)*torch.exp(-1j*h*kx[:, None]*vs[None, :]), dim=0).real
def kick(f, E, h): return torch.fft.ifft(torch.fft.fft(f, dim=1)*torch.exp(1j*h*E[:, None]*kv[None, :]), dim=1).real
log = dict(args=vars(a), nx=nx, nv=nv, Lx=Lx, hx=hx, dv=dv, steps=[], sec=[]); out_json = f'{R}/{a.tag}.json'; sx, sv = max(1, nx//512), max(1, nv//512)
for n in range(a.steps+1):
    rh0 = modes(f); _, ee = field(rh0); rec = dict(step=n, t=n*dt, ee=ee, mass=float(f.sum())*hx*dv/Lx, l2=math.sqrt(float((f*f).sum())*hx*dv), ke=0.5*float((f*vs[None, :]**2).sum())*hx*dv, fmin=float(f.min()), fmax=float(f.max()))
    if n % a.save_every == 0:
        np.save(f'{R}/slices/{a.tag}_s{n}_xv.npy', f[::sx, ::sv].float().cpu().numpy())
        if a.full: np.save(f'{R}/slices/{a.tag}_s{n}_full.npy', f.float().cpu().numpy())
    if n < a.steps:
        torch.cuda.synchronize(); t0 = time.time(); f = drift(f, 0.5*dt); rh = modes(f); E, _ = field(rh); f = kick(f, E, dt); f = drift(f, 0.5*dt); torch.cuda.synchronize(); log['sec'].append(time.time()-t0)
        if a.hist: H.append(rh[hidx].cpu())
    log['steps'].append(rec)
    if n % 100 == 0 or n == a.steps:
        print(json.dumps({k_: (float(f'{v_:.6g}') if isinstance(v_, float) else v_) for k_, v_ in rec.items()}), flush=True); json.dump(log, open(out_json, 'w'))
        if a.hist and H: np.save(f'{R}/hist/{a.tag}_rhoh.npy', torch.stack(H).numpy())
log['wall'] = time.time() - t_start; log['finished'] = True; json.dump(log, open(out_json, 'w'))
