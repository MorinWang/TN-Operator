"""Shared pieces of the phase-space learning stream (klearn). Same problem and scheme as vlasov4d.py:
  f_t + v.grad_x f - E.grad_v f = 0,  div E = 1 - rho,  x in [0,10pi)^2 periodic,  v in [-7,7)^2,
backward semi-Lagrangian Strang steps (half drift, kick, half drift) with multilinear interpolation.
A long step is the composition of K such stages with a prescribed sequence of stage fields and ONE interpolation.
Everything here is copied or generalised from vlasov4d.py; the shared files are not modified."""
import math, numpy as np, torch, torch.nn.functional as F
Lx = 10*math.pi; k0 = 2*math.pi/Lx; vmax = 7.0; DT = 0.2; Kc = 8; Ng = 128; NM = (2*Kc+1)**2; JB = 20   # JB: longest step (in small steps)

_cache = {}
def mode_table(dev):
    if ('m', dev) not in _cache:
        m = torch.arange(-Kc, Kc+1, device=dev); MX, MY = torch.meshgrid(m, m, indexing='ij'); _cache[('m', dev)] = (MX.reshape(-1), MY.reshape(-1))
    return _cache[('m', dev)]

def e_modes(rho_hat):
    """density modes (..., NM) complex -> (Ex_hat, Ey_hat); E = -grad phi, -lap phi = 1 - rho"""
    mx, my = mode_table(rho_hat.device); kx, ky = k0*mx, k0*my; k2 = kx**2 + ky**2
    inv = torch.where(k2 > 0, 1/k2.clamp_min(1e-12), torch.zeros_like(k2))
    return 1j*kx*inv*rho_hat, 1j*ky*inv*rho_hat

def e_energy(rho_hat):
    Ex, Ey = e_modes(rho_hat); return 0.5*Lx*Lx*(Ex.abs()**2 + Ey.abs()**2).sum(-1)

def field_grid(rho_hat):
    """density modes (..., NM) complex -> E on the Ng^2 grid, (..., 2, Ng, Ng) float32 (differentiable)"""
    mx, my = mode_table(rho_hat.device); Ex, Ey = e_modes(rho_hat)
    A = torch.zeros(*rho_hat.shape[:-1], 2, Ng, Ng, dtype=rho_hat.dtype, device=rho_hat.device)
    A[..., 0, mx % Ng, my % Ng] = Ex; A[..., 1, mx % Ng, my % Ng] = Ey
    return (torch.fft.ifft2(A)*Ng*Ng).real.float()

def sample_E(Eg, X):
    """Eg (B,2,Ng,Ng), X (B,P,2) physical positions -> (B,P,2); bilinear, periodic"""
    Ep = F.pad(Eg, (0, 1, 0, 1), mode='circular'); g = (torch.remainder(X, Lx)*(2/Lx) - 1).to(Eg.dtype)
    out = F.grid_sample(Ep, torch.stack([g[..., 1], g[..., 0]], -1)[:, :, None, :], mode='bilinear', padding_mode='border', align_corners=True)
    return out[..., 0].transpose(1, 2).to(X.dtype)

def stage_back(P, Eg, dt=DT, ox=0.0, ov=0.0):
    """one kick-drift stage backwards in time: P (B,M,4) arrival points -> departure points.
    ox, ov: offsets of the grid nodes (coordinates are relative to them; used by block-averaged coarse grids)"""
    X1 = P[..., :2] - 0.5*dt*(P[..., 2:] + ov); V = P[..., 2:] + dt*sample_E(Eg, X1 + ox)
    return torch.cat([X1 - 0.5*dt*(V + ov), V], -1)

def long_back(P, Egs, dt=DT, ox=0.0, ov=0.0):
    """Egs (B,K,2,Ng,Ng) stage fields in time order; the backward map applies the last stage first"""
    for j in range(Egs.shape[1]-1, -1, -1): P = stage_back(P, Egs[:, j], dt, ox, ov)
    return P

_bits = {}
def corners(Q, N):
    """multilinear interpolation data at points Q (...,4): corner indices (...,16,4), weights (...,16); zero outside the velocity box"""
    dev = Q.device; hx = Lx/N; dv = 2*vmax/N
    if dev not in _bits: _bits[dev] = torch.stack([((torch.arange(16, device=dev) >> (3-q)) & 1) for q in range(4)], 1)
    b = _bits[dev]; g = torch.cat([torch.remainder(Q[..., :2], Lx)/hx, (Q[..., 2:] + vmax)/dv], -1); i0 = torch.floor(g.detach()).long(); t = (g - i0).float()
    idx = i0[..., None, :] + b; w = torch.where(b.bool(), t[..., None, :], 1 - t[..., None, :]).prod(-1)
    ix = torch.remainder(idx[..., :2], N); iv = idx[..., 2:]; ok = ((iv >= 0) & (iv < N)).all(-1)
    return torch.cat([ix, iv.clamp(0, N-1)], -1), w*ok

def interp4(f, Q):
    """f (B,N,N,N,N), Q (B,M,4) -> (B,M); differentiable in Q"""
    N = f.shape[-1]; idx, w = corners(Q, N); flat = ((idx[..., 0]*N + idx[..., 1])*N + idx[..., 2])*N + idx[..., 3]
    return (torch.gather(f.reshape(f.shape[0], -1), 1, flat.reshape(f.shape[0], -1)).reshape(flat.shape)*w).sum(-1)

def phys(idx, N):
    idx = idx.double(); hx = Lx/N; dv = 2*vmax/N
    return torch.stack([idx[..., 0]*hx, idx[..., 1]*hx, -vmax + idx[..., 2]*dv, -vmax + idx[..., 3]*dv], -1)

def pullback_dense(f, Egs, dt=DT, ox=0.0, ov=0.0):
    """f (N,N,N,N) at t_n and K stage fields (K,2,Ng,Ng) in time order -> f at t_n + K dt on the grid (one interpolation)"""
    N = f.shape[0]; dev = f.device; ar = torch.arange(N, device=dev); rest = torch.cartesian_prod(ar, ar, ar); out = []; nb = max(1, min(N, (64**3)//N**3))
    for i in range(0, N, nb):
        P = phys(torch.cat([torch.arange(i, min(i+nb, N), device=dev).repeat_interleave(N**3)[:, None], rest.repeat(min(i+nb, N)-i, 1)], 1), N)
        out.append(interp4(f[None], long_back(P[None], Egs[None], dt, ox, ov))[0])
    return torch.cat(out).reshape(N, N, N, N)

def low_modes(f):
    """Fm (NM,N,N): Fourier coefficients in x of f for the retained modes, still resolved in velocity; modes beyond the grid are zero"""
    N = f.shape[0]; dev = f.device; mx, my = mode_table(dev)
    Fm = torch.fft.fft2(f.double(), dim=(0, 1))[mx % N, my % N]
    return Fm*((mx.abs() < N/2) & (my.abs() < N/2))[:, None, None]

def diagnostics(f, J=JB, dt=DT, ox=0.0, ov=0.0):
    """All cheap readings of f used by the field predictors (for a tensor train each is a contraction with product states):
       ball (J,NM): density modes after a free drift of (j+1/2) dt, j = 0..J-1 (ball[0] is the stage density of the scheme)
       gbg  (J,NM): characteristic function of the x-averaged distribution at k*u*dt, u = 0..J-1
       mom  (6,NM): modes of n, Jx, Jy, Pxx, Pxy, Pyy (raw second moments)"""
    N = f.shape[0]; dev = f.device; mx, my = mode_table(dev); kx, ky = (k0*mx).double(), (k0*my).double(); dv = 2*vmax/N; c = dv*dv/N**2
    vv = -vmax + ov + torch.arange(N, device=dev).double()*dv; Fm = low_modes(f)*torch.exp(-1j*(kx + ky)*ox)[:, None, None]
    tau = (torch.arange(J, device=dev).double() + 0.5)*dt
    ball = torch.einsum('mab,jma,jmb->jm', Fm, torch.exp(-1j*tau[:, None, None]*kx[None, :, None]*vv), torch.exp(-1j*tau[:, None, None]*ky[None, :, None]*vv))*c
    u = torch.arange(J, device=dev).double()*dt; F0 = Fm[(mx == 0) & (my == 0)][0]
    gbg = torch.einsum('ab,jma,jmb->jm', F0, torch.exp(-1j*u[:, None, None]*kx[None, :, None]*vv), torch.exp(-1j*u[:, None, None]*ky[None, :, None]*vv))*c
    W = torch.stack([torch.ones_like(vv), vv, vv*vv]).to(Fm.dtype); pa = [0, 1, 0, 2, 1, 0]; pb = [0, 0, 1, 0, 1, 2]
    mom = torch.einsum('mab,qa,qb->qm', Fm, W[pa], W[pb])*c
    return dict(ball=ball, gbg=gbg, mom=mom)

def linear_response(ball, gbg, M, dt=DT):
    """Stage densities over M small steps from linear theory about the x-averaged state (exact for the discrete scheme to first
    order in the perturbation): rho_j = ball_j - dt^2 sum_{i<j} (j-i) g((j-i) dt k) rho_i.   ball, gbg (..., J, NM) -> (..., M, NM)"""
    rho = []
    for j in range(M):
        r = ball[..., j, :]
        for i in range(j): r = r - dt*dt*(j-i)*gbg[..., j-i, :]*rho[i]
        rho.append(r)
    return torch.stack(rho, -2)

def restrict(f, Nc):
    """block mean of a dense f to Nc^4 (Nc divides N) and the offsets (ox, ov) of the coarse nodes; otherwise multilinear sampling at the coarse nodes"""
    N = f.shape[0]
    if N % Nc == 0:
        r = N//Nc; return f.reshape(Nc, r, Nc, r, Nc, r, Nc, r).mean((1, 3, 5, 7)), 0.5*(r-1)*Lx/N, 0.5*(r-1)*2*vmax/N
    ar = torch.arange(Nc, device=f.device); P = phys(torch.cartesian_prod(ar, ar, ar, ar), Nc)
    return interp4(f[None], P[None])[0].reshape(Nc, Nc, Nc, Nc), 0.0, 0.0

def coarse_history(fc, ox, ov, M, rho0=None):
    """Stage densities of M small steps of the dense solver on a coarse grid started from fc. If rho0 (the exact stage-0 density of the
    fine state) is given, only the increments come from the coarse run: rho_j = rho0 + (rho^c_j - rho^c_0)."""
    rho = []
    for j in range(M):
        r = diagnostics(fc, J=1, ox=ox, ov=ov)['ball'][0]; rho.append(r)
        if j < M-1: fc = pullback_dense(fc, field_grid(r[None]), ox=ox, ov=ov)
    rho = torch.stack(rho)
    return rho if rho0 is None else rho0[None] + (rho - rho[:1])

def f0_eval(P, prm):
    """initial condition: sum of Gaussian beams, each with its own density perturbation. P (...,4)"""
    x, y, vx, vy = P.unbind(-1); f = 0
    for (w, ux, uy, s), pert in zip(prm['beams'], prm['pert']):
        mod = 1
        for mx, my, a, ph in pert: mod = mod + a*torch.cos(k0*(mx*x + my*y) + ph)
        f = f + w/(2*math.pi*s*s)*torch.exp(-((vx-ux)**2 + (vy-uy)**2)/(2*s*s))*mod
    return f

def f0_dense(prm, N, dev):
    ar = torch.arange(N, device=dev); rest = torch.cartesian_prod(ar, ar, ar)
    return torch.cat([f0_eval(phys(torch.cat([torch.full((N**3, 1), i, device=dev), rest], 1), N), prm) for i in range(N)]).reshape(N, N, N, N).float()

CANON = dict(kind='ts', beams=[(0.5, 2.4, 0.0, 1.0), (0.5, -2.4, 0.0, 1.0)], pert=[[(1, 0, 0.02, 0.0), (1, 1, 0.02, 0.0), (0, 1, 0.02, 0.0)]]*2)

def sample_ic(kind, rng):
    """Random member of the family. In-distribution kinds: ts (two-stream), landau, bump. Out-of-distribution kinds:
    ts_fast, ts_cold, ts_strong, ts_m3, ts_asym, landau_strong."""
    def pert(amin, amax, mmin=1, mmax=2, pm=0.5):
        cand = [(mx, my) for mx in range(0, mmax+1) for my in range(-mmax, mmax+1) if (mx > 0 or my > 0) and max(abs(mx), abs(my)) >= mmin]
        sel = [c for c in cand if rng.random() < pm] or [cand[rng.integers(len(cand))]]
        return [(mx, my, float(np.exp(rng.uniform(np.log(amin), np.log(amax)))), float(rng.uniform(0, 2*np.pi))) for mx, my in sel]
    def share(beams, p):   # the same perturbation on every beam, or (30%) an independent one per beam
        return [p]*len(beams) if rng.random() < 0.7 else [p] + [pert(min(a for *_, a, _ in p), max(a for *_, a, _ in p) + 1e-9) for _ in beams[1:]]
    th = 0.0 if rng.random() < 0.5 else float(rng.uniform(0, np.pi)); c, s = math.cos(th), math.sin(th)
    if kind.startswith('ts'):
        v0 = rng.uniform(2.0, 3.0); sg = rng.uniform(0.6, 1.1); w = 0.5; amin, amax, mmin, mmax = 0.005, 0.05, 1, 2
        if kind == 'ts_fast': v0 = rng.uniform(3.1, 3.5); sg = rng.uniform(0.7, 1.0)
        if kind == 'ts_cold': sg = rng.uniform(0.42, 0.55)
        if kind == 'ts_strong': amin, amax = 0.08, 0.15
        if kind == 'ts_m3': mmin, mmax = 3, 3
        if kind == 'ts_asym': w = rng.uniform(0.65, 0.8); sg = rng.uniform(0.7, 1.0)
        beams = [(w, 2*v0*(1-w)*c, 2*v0*(1-w)*s, sg), (1-w, -2*v0*w*c, -2*v0*w*s, sg)]; p = pert(amin, amax, mmin, mmax, 0.3 if (mmax == 3 or kind == 'ts_strong') else 0.5)
    elif kind.startswith('landau'):
        beams = [(1.0, 0.0, 0.0, rng.uniform(0.8, 1.2))]; p = pert(0.005, 0.1) if kind == 'landau' else pert(0.2, 0.5, pm=0.15)
    elif kind == 'bump':
        nb = rng.uniform(0.08, 0.25); vb = rng.uniform(3.0, 4.5)
        beams = [(1-nb, 0.0, 0.0, rng.uniform(0.8, 1.1)), (nb, vb*c, vb*s, rng.uniform(0.4, 0.7))]; p = pert(0.005, 0.05)
    else: raise ValueError(kind)
    beams = [tuple(float(z) for z in b) for b in beams]
    return dict(kind=kind, beams=beams, pert=share(beams, p))
