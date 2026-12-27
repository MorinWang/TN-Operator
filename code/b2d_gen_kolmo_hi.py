"""Forced Kolmogorov flow at high resolution with a warm start (same equations and scheme as data_gen/gen_kolmogorov.py).
The spin-up runs on a coarse grid that already resolves the flow (256^2 at nu=1e-3), the state is zero-padded in Fourier
space to N^2, spun up for a short second period at N^2, then recorded. Saves the long spin-up at the fine resolution.
usage: python b2d_gen_kolmo_hi.py N nu n_traj B seed0 outdir T_burn_lo T_burn_hi T_rec dt_save [N_lo]"""
import sys, os, time, json, numpy as np, torch
torch.set_num_threads(1)
from common import resample_hat
N, nu, ntraj, B, seed0, out = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
T_lo, T_hi, T_rec, dt_save = (float(a) for a in sys.argv[7:11]); N_lo = int(sys.argv[11]) if len(sys.argv) > 11 else 256
kf, alpha = 4, 0.1; dev = torch.device('cuda'); os.makedirs(out, exist_ok=True)
class Solver:
    def __init__(s, N):
        s.N = N; k = torch.fft.fftfreq(N, 1.0/N, device=dev); kx, ky = torch.meshgrid(k, k, indexing='ij'); s.k2 = kx**2 + ky**2
        s.k2i = torch.where(s.k2 == 0, torch.zeros_like(s.k2), 1.0/s.k2.clamp_min(1e-12)); s.mask = ((kx.abs() < N/3) & (ky.abs() < N/3)).to(torch.complex64)
        y = torch.arange(N, device=dev)*2*np.pi/N; s.fh = torch.fft.fft2(-kf*torch.cos(kf*y[None, :].expand(N, N))).to(torch.complex64)
        s.ikx, s.iky = (1j*kx).to(torch.complex64), (1j*ky).to(torch.complex64)
    def nonlin(s, wh):
        psi = wh*s.k2i; u = torch.fft.ifft2(s.iky*psi).real; v = torch.fft.ifft2(-s.ikx*psi).real
        return -torch.fft.fft2(u*torch.fft.ifft2(s.ikx*wh).real + v*torch.fft.ifft2(s.iky*wh).real)*s.mask - alpha*wh + s.fh
    def umax(s, wh):
        psi = wh*s.k2i; return float(torch.sqrt(torch.fft.ifft2(s.iky*psi).real**2 + torch.fft.ifft2(-s.ikx*psi).real**2).amax())
    def advance(s, wh):
        """one save interval: CFL 0.4 on the current max speed, integer number of steps"""
        dt = min(0.4*(2*np.pi/s.N)/max(s.umax(wh), 1.0), dt_save/2); n = int(np.ceil(dt_save/dt)); dt = dt_save/n
        E = torch.exp(-nu*s.k2*dt/2).to(torch.complex64); E2 = E*E
        for _ in range(n):
            a = s.nonlin(wh); b = s.nonlin(E*(wh+0.5*dt*a)); c = s.nonlin(E*wh+0.5*dt*b); d = s.nonlin(E2*wh+dt*E*c)
            wh = E2*wh + dt/6*(E2*a + 2*E*(b+c) + d)
        return wh, n
lo, hi = Solver(N_lo), Solver(N)
for b0 in range(0, ntraj, B):
    nb = min(B, ntraj-b0); t0 = time.time(); g = torch.Generator(device='cpu').manual_seed(seed0+b0)
    wh = (resample_hat(torch.fft.fft2(torch.randn(nb, 32, 32, generator=g)).to(torch.complex64), N_lo).to(dev))*lo.mask
    for _ in range(int(round(T_lo/dt_save))): wh, _ = lo.advance(wh)
    wh = resample_hat(wh, N)*hi.mask
    for _ in range(int(round(T_hi/dt_save))): wh, _ = hi.advance(wh)
    frames = []; nsteps = 0
    for s in range(int(round(T_rec/dt_save))+1):
        frames.append(torch.fft.ifft2(wh).real.cpu().numpy().astype(np.float32)); wh, n = hi.advance(wh); nsteps += n
        if not torch.isfinite(wh).all(): raise RuntimeError('blow-up')
    arr = np.stack(frames, 1)
    for i in range(nb): np.save(f'{out}/traj_{b0+i:03d}.npy', arr[i])
    Z = (wh.abs()**2).mean(0); tail = float(Z[torch.sqrt(hi.k2) > 0.8*N/3].sum()/Z.sum())
    print(f'traj {b0}-{b0+nb-1}: mean steps/save {nsteps/len(frames):.0f}, {arr.shape}, |w| max {np.abs(arr).max():.2f}, w std {arr.std():.3f}, umax {hi.umax(wh):.2f}, tail-enstrophy {tail:.1e}, {time.time()-t0:.0f}s', flush=True)
json.dump(dict(N=N, nu=nu, kf=kf, alpha=alpha, T_burn=T_lo+T_hi, T_rec=T_rec, dt_save=dt_save, dtype='float32 vorticity', warm_start=dict(N_lo=N_lo, T_burn_lo=T_lo, T_burn_hi=T_hi)), open(f'{out}/meta.json', 'w'), indent=1)
