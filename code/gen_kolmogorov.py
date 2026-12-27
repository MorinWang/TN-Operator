"""Forced 2D Kolmogorov flow, vorticity form, periodic [0,2pi)^2, pseudo-spectral, GPU, complex64.
  d_t w + u.grad w = nu lap w - alpha w + f,   f = -kf cos(kf y)  (curl of F_x = sin(kf y))
Integrating-factor RK4 for the viscous term, 2/3 dealiasing, dt re-planned at every save point (CFL 0.4).
B trajectories are integrated together. Spin-up T_burn, then save every dt_save for T_rec.
Usage: python gen_kolmogorov.py N nu n_traj B seed0 outdir [T_burn T_rec dt_save]"""
import sys, os, time, json, numpy as np, torch
torch.set_num_threads(1)
N, nu, ntraj, B, seed0, out = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
T_burn, T_rec, dt_save = (float(a) for a in (sys.argv[7:10] if len(sys.argv) > 9 else (50, 40, 0.2)))
kf, alpha = 4, 0.1
dev = torch.device('cuda'); os.makedirs(out, exist_ok=True)
k = torch.fft.fftfreq(N, 1.0/N, device=dev); kx, ky = torch.meshgrid(k, k, indexing='ij')
k2 = kx**2 + ky**2; k2i = torch.where(k2 == 0, torch.zeros_like(k2), 1.0/k2.clamp_min(1e-12))
mask = ((kx.abs() < N/3) & (ky.abs() < N/3)).to(torch.complex64)
y = torch.arange(N, device=dev)*2*np.pi/N; Y = y[None, :].expand(N, N)
fh = torch.fft.fft2(-kf*torch.cos(kf*Y)).to(torch.complex64)
ikx, iky = (1j*kx).to(torch.complex64), (1j*ky).to(torch.complex64)
def nonlin(wh):
    psi = wh*k2i; u = torch.fft.ifft2(iky*psi).real; v = torch.fft.ifft2(-ikx*psi).real
    wx = torch.fft.ifft2(ikx*wh).real; wy = torch.fft.ifft2(iky*wh).real
    return -torch.fft.fft2(u*wx + v*wy)*mask - alpha*wh + fh
def umax(wh):
    psi = wh*k2i; u = torch.fft.ifft2(iky*psi).real; v = torch.fft.ifft2(-ikx*psi).real
    return float(torch.sqrt(u**2+v**2).amax())
meta = dict(N=N, nu=nu, kf=kf, alpha=alpha, T_burn=T_burn, T_rec=T_rec, dt_save=dt_save, dtype='float32 vorticity')
for b0 in range(0, ntraj, B):
    nb = min(B, ntraj-b0); t0 = time.time()
    g = torch.Generator(device='cpu').manual_seed(seed0+b0)
    w0 = torch.randn(nb, 32, 32, generator=g)  # random large-scale initial vorticity
    W = torch.zeros(nb, N, N, dtype=torch.complex64); Wl = torch.fft.fft2(w0)*(N/32)**2
    W[:, :16, :16] = Wl[:, :16, :16]; W[:, :16, -16:] = Wl[:, :16, -16:]; W[:, -16:, :16] = Wl[:, -16:, :16]; W[:, -16:, -16:] = Wl[:, -16:, -16:]
    wh = W.to(dev)*mask
    def make(dt):
        E = torch.exp(-nu*k2*dt/2).to(torch.complex64); return E, E*E
    def step(wh, dt, E, E2):
        a = nonlin(wh); b = nonlin(E*(wh+0.5*dt*a)); c = nonlin(E*wh+0.5*dt*b); d = nonlin(E2*wh+dt*E*c)
        return E2*wh + dt/6*(E2*a + 2*E*(b+c) + d)
    def plan(wh):  # CFL 0.4 on the current max speed, integer number of steps per save interval
        dt = min(0.4*(2*np.pi/N)/max(umax(wh), 1.0), dt_save/2); n = int(np.ceil(dt_save/dt)); return dt_save/n, n
    t = 0.0
    while t < T_burn - 1e-9:
        dt, n = plan(wh); E, E2 = make(dt)
        for _ in range(n): wh = step(wh, dt, E, E2)
        t += dt_save
    frames = []; nsteps = 0
    for s in range(int(round(T_rec/dt_save))+1):
        frames.append(torch.fft.ifft2(wh).real.cpu().numpy().astype(np.float32))
        dt, n = plan(wh); E, E2 = make(dt); nsteps += n
        for _ in range(n): wh = step(wh, dt, E, E2)
        if not torch.isfinite(wh).all(): raise RuntimeError('blow-up')
    arr = np.stack(frames, 1)  # (nb, T, N, N)
    for i in range(nb): np.save(f'{out}/traj_{b0+i:03d}.npy', arr[i])
    print(f'traj {b0}-{b0+nb-1}: last dt={dt:.2e}, mean steps/save {nsteps/len(frames):.0f}, {arr.shape}, |w| max {np.abs(arr).max():.2f}, umax {umax(wh):.2f}, {time.time()-t0:.0f}s', flush=True)
json.dump(meta, open(f'{out}/meta.json', 'w'), indent=1)
