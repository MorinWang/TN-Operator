"""Direct solution of the dye equation, as a reference that does not use the flow map (every dye number is a difference from a grid run of the same split scheme).
    d_t c + u . grad c = kappa lap c
is integrated together with the 256^2 vorticity simulation of gen_decay.py (same seed, viscosity and initial condition),
pseudo-spectrally with the integrating-factor RK4 scheme and two-thirds dealiasing, on a grid of M x M points with
M = 2N or 4N, where N is the grid of the dye runs. The velocity is the spectral interpolation of the 256^2 velocity.
The dye, its front width (1.5 cells of the N grid) and its diffusivity are those of mixing.py at resolution N.
At t = 2, 4, 6, 8 the field on every (M/N)-th point is compared with the pull-back computation on the N grid
(mixing.py --maps dns --state dense), which composes the maps of the simulation over steps of half a turnover time.
usage: python dye_direct.py --N 2048 --M 4096"""
import argparse, json, math, os, time, numpy as np, torch
from common import resample_hat
p = argparse.ArgumentParser()
p.add_argument('--N', type=int, required=True); p.add_argument('--M', type=int, default=None); p.add_argument('--seed', type=int, default=2000)
p.add_argument('--mixtag', default=None, help='tag of the pull-back run to compare with (default dns_dense_N<N>)'); p.add_argument('--cfl', type=float, default=0.8); p.add_argument('--out', default='/root/tnop/results/dye_base'); p.add_argument('--mix', default='/root/tnop/results/mix')
a = p.parse_args(); dev = 'cuda'; torch.set_grad_enabled(False); os.makedirs(a.out, exist_ok=True); t_start = time.time()
N = a.N; M = a.M or 2*N; Nf = 256; nu = 5e-4; t0 = 1.0; dt_half = 0.5; sig = 0.91; dxN = 2*math.pi/N; kappa = (sig*dxN)**2/(2*dt_half); r = M//N
fft, ifft = torch.fft.fft2, torch.fft.ifft2
def grid(n):
    k = torch.fft.fftfreq(n, 1.0/n, device=dev); kx, ky = torch.meshgrid(k, k, indexing='ij'); k2 = kx**2 + ky**2
    return kx, ky, k2, ((kx.abs() < n/3) & (ky.abs() < n/3)).to(torch.complex64)
kx, ky, k2, mask = grid(Nf); k2i = torch.where(k2 == 0, torch.zeros_like(k2), 1.0/k2.clamp_min(1e-12)); ikx, iky = (1j*kx).to(torch.complex64), (1j*ky).to(torch.complex64)
KX, KY, K2, MASK = grid(M); IKX, IKY = (1j*KX).to(torch.complex64), (1j*KY).to(torch.complex64); del KX, KY
def init_w(seed, Mi=64, kp=6.0):                       # as in gen_decay.py
    rng = np.random.default_rng(seed); q = np.fft.fftfreq(Mi, 1.0/Mi); qx, qy = np.meshgrid(q, q, indexing='ij'); qq = np.hypot(qx, qy)
    amp = np.where(qq > 0, qq**2*np.exp(-(qq/kp)**2), 0); w0 = np.real(np.fft.ifft2(amp*np.exp(2j*np.pi*rng.random((Mi, Mi))))); w0 /= w0.std()
    W = np.fft.fftshift(np.fft.fft2(w0)); P = np.zeros((Nf, Nf), complex); o = (Nf-Mi)//2; P[o:o+Mi, o:o+Mi] = W
    return np.fft.fft2(np.real(np.fft.ifft2(np.fft.ifftshift(P)*(Nf/Mi)**2)))
def vel_hat(wh): psi = wh*k2i; return iky*psi, -ikx*psi
def rhs_w(wh):
    uh, vh = vel_hat(wh); u = ifft(uh).real; v = ifft(vh).real
    return -fft(u*ifft(ikx*wh).real + v*ifft(iky*wh).real)*mask
def rhs_c(wh, ch):
    uh, vh = vel_hat(wh); U = ifft(resample_hat(uh, M)).real; out = U*ifft(IKX*ch).real; del U
    V = ifft(resample_hat(vh, M)).real; out += V*ifft(IKY*ch).real; del V
    return -fft(out)*MASK
def umax(wh): uh, vh = vel_hat(wh); return float(torch.sqrt(ifft(uh).real**2 + ifft(vh).real**2).amax())
def advance(wh, ch, T, dx):
    dt = a.cfl*dx/max(umax(wh), 1e-3); n = max(1, int(np.ceil(T/dt))); dt = T/n
    E = torch.exp(-nu*k2*dt/2).to(torch.complex64); E2 = E*E
    if ch is not None: F = torch.exp(-kappa*K2*dt/2).to(torch.complex64); F2 = F*F
    for _ in range(n):
        a1 = rhs_w(wh); w2 = E*(wh + 0.5*dt*a1); a2 = rhs_w(w2); w3 = E*wh + 0.5*dt*a2; a3 = rhs_w(w3); w4 = E2*wh + dt*E*a3; a4 = rhs_w(w4)
        if ch is not None:
            b1 = rhs_c(wh, ch); b2 = rhs_c(w2, F*(ch + 0.5*dt*b1)); b3 = rhs_c(w3, F*ch + 0.5*dt*b2); b4 = rhs_c(w4, F2*ch + dt*F*b3)
            ch = F2*ch + dt/6*(F2*b1 + 2*F*(b2 + b3) + b4); del b1, b2, b3, b4
        wh = E2*wh + dt/6*(E2*a1 + 2*E*(a2 + a3) + a4)
    return wh, ch, n
wh = torch.tensor(init_w(a.seed), dtype=torch.complex64, device=dev)*mask
for _ in range(4): wh, _, _ = advance(wh, None, t0/4, 2*math.pi/Nf)          # spin-up to t0, as in gen_decay.py
xs = torch.arange(M, device=dev, dtype=torch.float64)*(2*math.pi/M)
c = torch.cat([(0.5*(1 + torch.tanh((1.2 - torch.sqrt((xs[b:b+256, None]-math.pi)**2 + (xs[None, :]-math.pi)**2))/(1.5*dxN)))).float() for b in range(0, M, 256)])
ch = fft(c.to(torch.complex64)); del c
log = dict(args=vars(a), N=N, M=M, kappa=kappa, steps=[]); tag = f'direct_N{N}_M{M}' + ('' if a.seed == 2000 else f'_f{a.seed}'); nst = 0; mixtag = a.mixtag or f'dns_dense_N{N}'
def record(j):
    c = ifft(ch).real[::r, ::r].contiguous(); rec = dict(step=j, t=j*dt_half, mean=float(c.mean()), var=float(c.var()), min=float(c.min()), max=float(c.max()), nsteps=nst, wall=time.time()-t_start)
    rec['tv'] = float(((torch.roll(c, -1, 0)-c).abs() + (torch.roll(c, -1, 1)-c).abs()).sum())
    if j % 4 == 0:
        np.save(f'{a.out}/{tag}_s{j}.npy', c.cpu().numpy().astype(np.float16))
        f = f'{a.mix}/{mixtag}_s{j}_full.npy'
        if os.path.exists(f):
            q = torch.tensor(np.load(f).astype(np.float32)).to(dev); d = q - c
            rec['pullback'] = dict(rel_l2=float(torch.linalg.vector_norm(d)/torch.linalg.vector_norm(c - c.mean())), front_shift_cells=float(((q > 0.5) != (c > 0.5)).sum())/rec['tv'], tv_pullback=float(((torch.roll(q, -1, 0)-q).abs() + (torch.roll(q, -1, 1)-q).abs()).sum()), var_pullback=float(q.var()))
    log['steps'].append(rec); print(json.dumps(rec), flush=True); json.dump(log, open(f'{a.out}/{tag}.json', 'w'))
record(0)
for j in range(1, 17):
    for _ in range(2):
        wh, ch, n = advance(wh, ch, 0.25, 2*math.pi/M); nst += n
    if not torch.isfinite(ch).all(): raise RuntimeError('blow-up')
    record(j)
