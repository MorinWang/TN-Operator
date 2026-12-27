"""Decaying 2D turbulence, vorticity form, periodic [0,2pi)^2, pseudo-spectral IF-RK4, GPU complex64.
Physics-scaled viscosity: nu = nu0 * (256/N)^2 (so the dissipation scale follows the grid).
The initial condition depends only on the seed (64^2 low modes, k_peak=6, std 1), not on N.
Frames are saved at t = t0 + j*dt_save. With --maps the backward flow-map displacement is
integrated too:  eta_t + u.grad(eta) = -u + nu*lap(eta),  X = x + eta  (label of the particle at x).
  interval map: reset to 0 at every saved frame (map over one frame interval)
  cumulative map: from t0, never reset.
Output per trajectory: w_<seed>.npy (T,N,N) float32; map_<seed>.npy (T-1,4,N,N) float32
(interval x,y; cumulative x,y at frames 1..T-1)."""
import os, time, json, argparse, numpy as np, torch
torch.set_num_threads(1)
p = argparse.ArgumentParser()
p.add_argument('--N', type=int, required=True); p.add_argument('--ntraj', type=int, required=True)
p.add_argument('--B', type=int, default=4); p.add_argument('--seed0', type=int, default=0)
p.add_argument('--out', required=True); p.add_argument('--maps', action='store_true')
p.add_argument('--nu0', type=float, default=5e-4); p.add_argument('--nu', type=float, default=None)
p.add_argument('--t0', type=float, default=1.0); p.add_argument('--dt_save', type=float, default=0.5)
p.add_argument('--nframes', type=int, default=17); p.add_argument('--kp', type=float, default=6.0)
p.add_argument('--cfl', type=float, default=0.5)
p.add_argument('--kf', type=int, default=0, help='Kolmogorov forcing -kf cos(kf y) with linear drag --alpha (0: no forcing)'); p.add_argument('--alpha', type=float, default=0.1)
p.add_argument('--slope', type=float, default=None, help='initial energy spectrum k^-slope between --kmin and --kmaxic (random phases) instead of the peaked spectrum'); p.add_argument('--kmin', type=float, default=4.0); p.add_argument('--kmaxic', type=float, default=None)
a = p.parse_args()
N = a.N; nu = a.nu if a.nu is not None else a.nu0*(256.0/N)**2
dev = torch.device('cuda'); os.makedirs(a.out, exist_ok=True)
k = torch.fft.fftfreq(N, 1.0/N, device=dev); kx, ky = torch.meshgrid(k, k, indexing='ij')
k2 = kx**2 + ky**2; k2i = torch.where(k2 == 0, torch.zeros_like(k2), 1.0/k2.clamp_min(1e-12))
mask = ((kx.abs() < N/3) & (ky.abs() < N/3)).to(torch.complex64)
ikx, iky = (1j*kx).to(torch.complex64), (1j*ky).to(torch.complex64)
fft, ifft = torch.fft.fft2, torch.fft.ifft2

def init_w(seed, M=64):
    rng = np.random.default_rng(seed)
    if a.slope is not None: M = N                                                # broadband: all modes of the grid
    q = np.fft.fftfreq(M, 1.0/M); qx, qy = np.meshgrid(q, q, indexing='ij'); qq = np.hypot(qx, qy)
    amp = np.where(qq > 0, qq**2*np.exp(-(qq/a.kp)**2), 0)
    if a.slope is not None:                                                      # E(k) ~ k^-slope  =>  |w_hat|^2 ~ k^(2 - slope)/k  per mode
        kc = a.kmaxic or N/4; amp = np.where((qq >= a.kmin) & (qq <= kc), np.maximum(qq, 1e-9)**(0.5*(1 - a.slope)), 0)*np.exp(-(qq/kc)**8)
    w0 = np.real(np.fft.ifft2(amp*np.exp(2j*np.pi*rng.random((M, M))))); w0 /= w0.std()
    W = np.fft.fftshift(np.fft.fft2(w0)); P = np.zeros((N, N), complex); o = (N-M)//2
    P[o:o+M, o:o+M] = W
    return np.fft.fft2(np.real(np.fft.ifft2(np.fft.ifftshift(P)*(N/M)**2)))

def vel_hat(wh):
    psi = wh*k2i; return iky*psi, -ikx*psi
FH = None
if a.kf: yy = torch.arange(N, device=dev)*2*np.pi/N; FH = fft((-a.kf*torch.cos(a.kf*yy))[None, :].expand(N, N)).to(torch.complex64)
def rhs(wh, eh):
    uh, vh = vel_hat(wh); u = ifft(uh).real; v = ifft(vh).real
    nw = -fft(u*ifft(ikx*wh).real + v*ifft(iky*wh).real)*mask
    if FH is not None: nw = nw - a.alpha*wh + FH
    ne = None
    if eh is not None:
        ne = -fft(u[:, None]*ifft(ikx*eh).real + v[:, None]*ifft(iky*eh).real)
        ne = (ne - torch.stack([uh, vh, uh, vh], 1))*mask
    return nw, ne
def umax(wh):
    uh, vh = vel_hat(wh); return float(torch.sqrt(ifft(uh).real**2 + ifft(vh).real**2).amax())
def advance(wh, eh, T):
    """integrate for time T with steps re-planned from the current max speed"""
    dx = 2*np.pi/N; dt = a.cfl*dx/max(umax(wh), 1e-3); n = max(1, int(np.ceil(T/dt))); dt = T/n
    E = torch.exp(-nu*k2*dt/2).to(torch.complex64); E2 = E*E
    for _ in range(n):
        a1, b1 = rhs(wh, eh)
        a2, b2 = rhs(E*(wh+0.5*dt*a1), None if eh is None else E*(eh+0.5*dt*b1))
        a3, b3 = rhs(E*wh+0.5*dt*a2, None if eh is None else E*eh+0.5*dt*b2)
        a4, b4 = rhs(E2*wh+dt*E*a3, None if eh is None else E2*eh+dt*E*b3)
        wh = E2*wh + dt/6*(E2*a1 + 2*E*(a2+a3) + a4)
        if eh is not None: eh = E2*eh + dt/6*(E2*b1 + 2*E*(b2+b3) + b4)
    return wh, eh, n

for b0 in range(0, a.ntraj, a.B):
    seeds = [a.seed0+b0+i for i in range(min(a.B, a.ntraj-b0))]
    if all(os.path.exists(f'{a.out}/w_{s:05d}.npy') for s in seeds): continue
    t_start = time.time()
    wh = torch.tensor(np.stack([init_w(s) for s in seeds]), dtype=torch.complex64, device=dev)*mask
    nsub = max(1, int(round(a.t0/a.dt_save))); steps = 0
    for _ in range(nsub):
        wh, _, n = advance(wh, None, a.t0/nsub); steps += n
    eh = torch.zeros(len(seeds), 4, N, N, dtype=torch.complex64, device=dev) if a.maps else None
    W = [ifft(wh).real.float().cpu().numpy()]; Mp = []
    for j in range(1, a.nframes):
        wh, eh, n = advance(wh, eh, a.dt_save); steps += n
        if not torch.isfinite(wh).all(): raise RuntimeError('blow-up')
        W.append(ifft(wh).real.float().cpu().numpy())
        if a.maps:
            Mp.append(ifft(eh).real.float().cpu().numpy()); eh[:, :2] = 0
    W = np.stack(W, 1)
    for i, s in enumerate(seeds):
        np.save(f'{a.out}/w_{s:05d}.npy', W[i])
        if a.maps: np.save(f'{a.out}/map_{s:05d}.npy', np.stack([m[i] for m in Mp], 0))
    # resolution check: enstrophy fraction beyond 0.8 of the dealiasing cutoff at the last frame
    Z = (wh.abs()**2).mean(0); kk = torch.sqrt(k2); tail = float(Z[kk > 0.8*N/3].sum()/Z.sum())
    print(f'N={N} nu={nu:.3e} seeds {seeds[0]}-{seeds[-1]} steps {steps} w_std end {W[:, -1].std():.3f} '
          f'umax {umax(wh):.2f} tail-enstrophy {tail:.1e} {time.time()-t_start:.0f}s', flush=True)
json.dump(dict(N=N, nu=nu, t0=a.t0, dt_save=a.dt_save, nframes=a.nframes, kp=a.kp, maps=a.maps, kf=a.kf, alpha=a.alpha, slope=a.slope),
          open(f'{a.out}/meta.json', 'w'), indent=1)
