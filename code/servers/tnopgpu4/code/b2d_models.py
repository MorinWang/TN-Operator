"""Models of the b2d work stream (two-dimensional learning and baselines). Shared files are imported, not edited.
FlowMapNO2      : FlowMapNO with ablation switches (Strang or Lie splitting; stream-function stages, unconstrained
                  velocity stages, or one unconstrained displacement of the departure points)
CoarseSolverPad : CoarseSolverMap with the 3/2 padding rule, so that all Nc^2 modes stay dynamically active
CoarseSolverEddy: the padded solver with a fitted spectral eddy damping (classical two-parameter closure)
PathForcing     : forcing integrated along the K-stage path (CoarseSolverPadF, CoarseSolverEddyF, FlowMapHybridF)
FlowMapHybrid   : coarse solver + learned correction of its stage stream functions (solver in the loop)
UNetOp          : modern U-Net with circular padding on the grid (b2d_unet.py)
CoarseFNOUp     : grid operator on the coarse grid + Fourier upsampling back to the input resolution"""
import math, torch, torch.nn as nn, torch.nn.functional as F
from common import FNO2d, resample_hat, resample, wavenumbers, sample_periodic, grid_points, diffuse
from models import FlowMapNO, EulerFNO, CoarseSolverMap
from b2d_unet import UNetOp
FIXED_SUB = None

class FlowMapNO2(FlowMapNO):
    """split: 'strang' (half diffusion, pull-back, half diffusion) | 'lie' (pull-back, full diffusion)
    head : 'stream' K stream functions, every stage divergence-free (the default; identical to FlowMapNO)
           'vel'    K unconstrained velocity fields added to the coarse velocity
           'disp'   stages use the frozen coarse velocity; the net adds one unconstrained displacement to the departure points"""
    def __init__(s, dt, Nc=64, K=4, width=32, modes=16, layers=4, forcing=None, wscale=1.0, split='strang', head='stream'):
        super().__init__(dt, Nc, K, width, modes, layers, learn=True, forcing=forcing, wscale=wscale)
        s.split, s.head, s.disp = split, head, None; nf = 1 if forcing else 0
        if head == 'vel': s.net = FNO2d(2, 2*K + nf, width, modes, layers, zero_last=True)
        elif head == 'disp': s.net = FNO2d(2, 2 + nf, width, modes, layers, zero_last=True)
    def velocities(s, w, nu=None):
        if s.head == 'stream': return super().velocities(w, nu)
        wh, kx, ky, k2, k2i = s.coarse(w); psih = wh*k2i; B, Nc, K = w.shape[0], s.Nc, s.K
        o = s.net(torch.stack([torch.fft.ifft2(wh).real, 30*torch.fft.ifft2(psih).real], 1)/s.wscale)
        vh = torch.stack([1j*ky*psih, -1j*kx*psih], 1)[:, None].expand(-1, K, -1, -1, -1); n = 2*K if s.head == 'vel' else 2
        if s.head == 'vel': vh = vh + torch.fft.fft2(o[:, :n].reshape(B, K, 2, Nc, Nc))*(s.wscale/4)
        else: s.disp = o[:, :2]*(s.wscale*s.dt/4)
        s.src = o[:, n]*(s.wscale*s.dt) if s.forcing is not None else None
        return torch.fft.ifft2(resample_hat(vh, 4*Nc)).real
    def departure(s, w, nu, N=None):
        N = N or w.shape[-1]; X = s.flow_map(s.velocities(w, nu), N)
        if s.head == 'disp': X = X + resample(s.disp, N).permute(0, 2, 3, 1)
        return X
    def forward(s, w, nu):
        N = w.shape[-1]; X = s.departure(w, nu, N); nd = s.dt*nu*torch.exp(s.log_nu_fac)
        wd = diffuse(w, 0.5*nd) if s.split == 'strang' else w
        wa = sample_periodic(wd[:, None], X, 'bicubic')[:, 0]
        if s.forcing is not None:
            kf, al = s.forcing['kf'], s.forcing['alpha']; y = grid_points(N, w.device, 1)[..., 1]; d = math.exp(-al*s.dt)
            wa = d*wa + 0.5*s.dt*(-kf*torch.cos(kf*y) - d*kf*torch.cos(kf*X[..., 1]))
        if s.src is not None: wa = wa + resample(s.src, N)
        return diffuse(wa, 0.5*nd if s.split == 'strang' else nd)

def departure_points(net, w, nu, N=None):
    """backward flow map of any map-based model on an N grid: (B,N,N,2)"""
    if hasattr(net, 'departure'): return net.departure(w, nu, N)
    return net.flow_map(net.velocities(w, nu), N or w.shape[-1])

def jacobian_det(X):
    """determinant of dX/dx for departure points X (B,N,N,2) on the periodic grid, central differences"""
    N = X.shape[1]; h = 2*math.pi/N; d = X - grid_points(N, X.device, 1)
    dx = (torch.roll(d, -1, 1) - torch.roll(d, 1, 1))/(2*h); dy = (torch.roll(d, -1, 2) - torch.roll(d, 1, 2))/(2*h)
    return (1 + dx[..., 0])*(1 + dy[..., 1]) - dy[..., 0]*dx[..., 1]

def solver_stage_psi(wh, nu, dt, K, sub0, forcing, pad=True, damp=None):
    """Pseudo-spectral solver on the grid of wh (B,Nc,Nc Fourier coefficients) over dt; returns the stream functions at
    the K stage mid-times (B,K,Nc,Nc), complex. pad=True: nonlinear term on a 3Nc/2 grid (no mode is frozen);
    pad=False: 2/3 truncation of the nonlinear term, exactly as CoarseSolverMap.
    damp: extra linear damping rate per mode (B,Nc,Nc), a classical closure (see CoarseSolverEddy)."""
    Nc = wh.shape[-1]; kx, ky = wavenumbers(Nc, wh.device); k2 = kx**2+ky**2; k2i = torch.where(k2 == 0, torch.zeros_like(k2), 1/k2.clamp_min(1e-9))
    nuv = nu.reshape(-1, 1, 1); al = 0.0; fh = 0.0
    if forcing is not None:
        al = forcing['alpha']; y = torch.arange(Nc, device=wh.device)*(2*math.pi/Nc)
        fh = torch.fft.fft2((-forcing['kf']*torch.cos(forcing['kf']*y))[None, :].expand(Nc, Nc))
    if pad:
        M = 3*Nc//2; qx, qy = wavenumbers(M, wh.device); q2 = qx**2 + qy**2; q2i = torch.where(q2 == 0, torch.zeros_like(q2), 1/q2.clamp_min(1e-9))
        def rhs(wh):
            wm = resample_hat(wh, M); psi = wm*q2i; u = torch.fft.ifft2(1j*qy*psi).real; v = torch.fft.ifft2(-1j*qx*psi).real
            return -resample_hat(torch.fft.fft2(u*torch.fft.ifft2(1j*qx*wm).real + v*torch.fft.ifft2(1j*qy*wm).real), Nc) - al*wh + fh
    else:
        mask = ((kx.abs() < Nc/3) & (ky.abs() < Nc/3)).to(wh.dtype)
        def rhs(wh):
            psi = wh*k2i; u = torch.fft.ifft2(1j*ky*psi).real; v = torch.fft.ifft2(-1j*kx*psi).real
            return -torch.fft.fft2(u*torch.fft.ifft2(1j*kx*wh).real + v*torch.fft.ifft2(1j*ky*wh).real)*mask - al*wh + fh
    if FIXED_SUB: sub = FIXED_SUB
    else:
        umax = 1e-3 + float(torch.fft.ifft2(1j*ky*wh*k2i).real.abs().max() + torch.fft.ifft2(1j*kx*wh*k2i).real.abs().max())
        sub = max(sub0, int(math.ceil(dt/(2*K)*umax/(0.4*2*math.pi/Nc))))
    h = dt/(K*2*sub); E = torch.exp(-(nuv*k2 + (0.0 if damp is None else damp))*h/2); E2 = E*E; out = []
    def step(wh):
        a1 = rhs(wh); a2 = rhs(E*(wh+0.5*h*a1)); a3 = rhs(E*wh+0.5*h*a2); a4 = rhs(E2*wh+h*E*a3)
        return E2*wh + h/6*(E2*a1 + 2*E*(a2+a3) + a4)
    for k in range(K):
        for _ in range(sub): wh = step(wh)
        out.append(wh*k2i)
        for _ in range(sub): wh = step(wh)
    return torch.stack(out, 1)

class CoarseSolverPad(CoarseSolverMap):
    """Same solver, nonlinear term evaluated on a 3Nc/2 grid (padding rule): no mode of the Nc grid is frozen."""
    pad = True
    def velocities(s, w, nu=None):
        wh, kx, ky, k2, k2i = s.coarse(w); s.src = None; ph = solver_stage_psi(wh, nu, s.dt, s.K, s.sub, s.forcing, s.pad)
        return torch.fft.ifft2(resample_hat(torch.stack([1j*ky*ph, -1j*kx*ph], 2), 4*s.Nc)).real

class CoarseSolverEddy(CoarseSolverPad):
    """Padded coarse solver with a classical closure: spectral eddy damping  c * w_rms * (|k|/k_max)^(2p)  added to the
    viscous term (p=1 is an eddy viscosity of Smagorinsky type, p>1 a hyperviscosity); w_rms is the r.m.s. of the
    coarse-grained vorticity, k_max = Nc/2. The two numbers c and p are fitted on training data by b2d_tune_eddy.py."""
    def __init__(s, dt, Nc=64, c=0.0, p=1, K=8, sub=2, forcing=None):
        super().__init__(dt, Nc, K, sub, forcing); s.c, s.p = c, p
    def velocities(s, w, nu=None):
        wh, kx, ky, k2, k2i = s.coarse(w); s.src = None; wr = torch.fft.ifft2(wh).real.std((-2, -1)).reshape(-1, 1, 1)
        ph = solver_stage_psi(wh, nu, s.dt, s.K, s.sub, s.forcing, True, s.c*wr*(k2/(s.Nc/2)**2)**s.p)
        return torch.fft.ifft2(resample_hat(torch.stack([1j*ky*ph, -1j*kx*ph], 2), 4*s.Nc)).real

class PathForcing:
    """Mixin for the forced flow: the forcing is integrated along the K-stage path of the backward map (composite
    trapezoid with the drag factor) instead of the two end points used by FlowMapNO.forward. With K = 1 the two agree.
    Any learned source term (s.src) is added as before."""
    def forward(s, w, nu):
        N = w.shape[-1]; V = s.velocities(w, nu); X = grid_points(N, V.device, V.shape[0]); h = s.dt/s.K; nd = 0.5*s.dt*nu*torch.exp(s.log_nu_fac)
        if s.forcing is not None: kf, al = s.forcing['kf'], s.forcing['alpha']; S = 0.5*h*(-kf*torch.cos(kf*X[..., 1]))
        for j, k in enumerate(range(s.K-1, -1, -1)):
            v1 = sample_periodic(V[:, k], X, 'bilinear').permute(0, 2, 3, 1); X = X - h*sample_periodic(V[:, k], X - 0.5*h*v1, 'bilinear').permute(0, 2, 3, 1)
            if s.forcing is not None: S = S + (0.5 if j == s.K-1 else 1.0)*h*math.exp(-al*(j+1)*h)*(-kf*torch.cos(kf*X[..., 1]))
        if getattr(s, 'head', None) == 'disp' and s.disp is not None: X = X + resample(s.disp, N).permute(0, 2, 3, 1)
        wa = sample_periodic(diffuse(w, nd)[:, None], X, 'bicubic')[:, 0]
        if s.forcing is not None: wa = math.exp(-al*s.dt)*wa + S
        if s.src is not None: wa = wa + resample(s.src, N)
        return diffuse(wa, nd)

class CoarseSolverPadF(PathForcing, CoarseSolverPad): pass
class CoarseSolverEddyF(PathForcing, CoarseSolverEddy): pass

class FlowMapHybrid(FlowMapNO2):
    """Coarse solver + learned correction (solver in the loop, no gradient through it): the K stage stream functions are
    those of the pseudo-spectral solver on the Nc grid; a small FNO that reads the coarse vorticity, its stream function
    and the solver's last stream function adds a correction to every stage. At initialisation it is the solver.
    eddy=(c, p): the solver carries the fitted eddy damping of CoarseSolverEddy, so the net is asked to add to the best
    classical closure rather than to rediscover it."""
    def __init__(s, dt, Nc=64, K=8, width=32, modes=16, layers=4, forcing=None, wscale=1.0, split='strang', pad=True, sub=2, eddy=None):
        super().__init__(dt, Nc, K, width, modes, layers, forcing, wscale, split, 'stream'); s.pad, s.sub, s.eddy = pad, sub, eddy
        s.net = FNO2d(3, K + (1 if forcing else 0), width, modes, layers, zero_last=True)
        s.psi_cache = None          # training only: solver stream functions computed once per sample (the solver is not trained)
    def solver_psi(s, wh, nu):
        damp = None
        if s.eddy is not None:
            kx, ky = wavenumbers(s.Nc, wh.device); damp = s.eddy[0]*torch.fft.ifft2(wh).real.std((-2, -1)).reshape(-1, 1, 1)*((kx**2+ky**2)/(s.Nc/2)**2)**s.eddy[1]
        return solver_stage_psi(wh, nu, s.dt, s.K, s.sub, s.forcing, s.pad, damp)
    def velocities(s, w, nu=None):
        wh, kx, ky, k2, k2i = s.coarse(w)
        with torch.no_grad(): ph = s.psi_cache if s.psi_cache is not None else s.solver_psi(wh, nu)
        o = s.net(torch.stack([torch.fft.ifft2(wh).real, 30*torch.fft.ifft2(wh*k2i).real, 30*torch.fft.ifft2(ph[:, -1]).real], 1)/s.wscale)
        ph = ph + torch.fft.fft2(o[:, :s.K])*(s.wscale/30); s.src = o[:, s.K]*(s.wscale*s.dt) if s.forcing is not None else None
        return torch.fft.ifft2(resample_hat(torch.stack([1j*ky*ph, -1j*kx*ph], 2), 4*s.Nc)).real

class FlowMapHybridF(PathForcing, FlowMapHybrid): pass
class FlowMapNO2F(PathForcing, FlowMapNO2): pass      # Strang splitting only

class CoarseFNOUp(nn.Module):
    """Grid operator on the coarse grid + Fourier upsampling: the input is truncated to Nc^2, an FNO predicts the next
    coarse field, zero padding in Fourier space returns it to the input resolution.
    hi='zero': modes beyond the coarse grid are dropped; hi='keep': they are copied unchanged from the input."""
    def __init__(s, Nc=64, width=64, modes=32, hi='zero'):
        super().__init__(); s.Nc, s.hi = Nc, hi; s.net = FNO2d(1, 1, width, modes, 4)
    def coarse_step(s, wc): return wc + s.net(wc[:, None])[:, 0]
    def forward(s, w, nu=None):
        N = w.shape[-1]; wc = resample(w, s.Nc); out = resample(s.coarse_step(wc), N)
        return out + (w - resample(wc, N)) if s.hi == 'keep' else out

def build_model(cfg, dt, forcing=None, wscale=1.0):
    """cfg = the args dict stored in the training log"""
    m = cfg['model']
    if m == 'lag': return (FlowMapNO2F if cfg.get('pathf') else FlowMapNO2)(dt, cfg['Nc'], cfg['K'], cfg.get('width') or 32, cfg.get('modes') or 16, forcing=forcing, wscale=wscale,
                                     split=cfg.get('split') or 'strang', head=cfg.get('head') or 'stream')
    if m == 'hyb': return (FlowMapHybridF if cfg.get('pathf') else FlowMapHybrid)(dt, cfg['Nc'], cfg['K'], cfg.get('width') or 32, cfg.get('modes') or 16, forcing=forcing, wscale=wscale, pad=not cfg.get('nopad'),
                                      eddy=(cfg['eddy_c'], cfg['eddy_p']) if cfg.get('eddy_c') is not None else None)
    if m == 'fno': return EulerFNO(cfg.get('width') or 48, cfg.get('modes') or 32)
    if m == 'unet': return UNetOp(cfg.get('width') or 16)
    if m == 'fnoup': return CoarseFNOUp(cfg['Nc'], cfg.get('width') or 64, cfg.get('modes') or 32)
    raise ValueError(m)

def count_params(net):
    """(number of stored tensors entries, number of real degrees of freedom: a complex weight counts twice)"""
    return sum(q.numel() for q in net.parameters()), sum(q.numel()*(2 if q.is_complex() else 1) for q in net.parameters())
