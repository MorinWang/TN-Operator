"""Two operators for 2D vorticity over a time step dt.
FlowMapNO : a small FNO on a coarse grid reads the coarse-grained vorticity and predicts K effective
            stream functions; their velocities are composed into a backward flow map; the full-resolution
            field is pulled back along the map and diffused. The learned part never sees the fine grid.
EulerFNO  : the usual grid operator, FNO predicting the next vorticity at the resolution of the input."""
import math, torch, torch.nn as nn
from common import FNO2d, resample_hat, resample, wavenumbers, sample_periodic, grid_points, diffuse
FIXED_SUB = None

class FlowMapNO(nn.Module):
    """forcing: None, or dict(kf, alpha) for  w_t + u.grad w = nu lap w - alpha w - kf cos(kf y)."""
    def __init__(s, dt, Nc=64, K=4, width=32, modes=16, layers=4, learn=True, cubic=True, forcing=None, wscale=1.0):
        super().__init__(); s.dt, s.Nc, s.K, s.learn, s.cubic, s.forcing, s.wscale = dt, Nc, K, learn, cubic, forcing, wscale
        s.net = FNO2d(2, K + (1 if forcing else 0), width, modes, layers, zero_last=True)
        s.log_nu_fac = nn.Parameter(torch.zeros(()))
    def coarse(s, w):
        Nc = s.Nc; wh = resample_hat(torch.fft.fft2(w), Nc); kx, ky = wavenumbers(Nc, w.device)
        k2 = kx**2+ky**2; k2i = torch.where(k2 == 0, torch.zeros_like(k2), 1/k2.clamp_min(1e-9))
        return wh, kx, ky, k2, k2i
    def velocities(s, w, nu=None):
        """w (B,N,N) -> (B,K,2,Nv,Nv) velocities of the K stages on a 4x finer grid than Nc; also sets s.src"""
        wh, kx, ky, k2, k2i = s.coarse(w); psih = wh*k2i; ph = psih[:, None].expand(-1, s.K, -1, -1); s.src = None
        if s.learn:
            o = s.net(torch.stack([torch.fft.ifft2(wh).real, 30*torch.fft.ifft2(psih).real], 1)/s.wscale)
            ph = ph + torch.fft.fft2(o[:, :s.K])*(s.wscale/30)
            if s.forcing is not None: s.src = o[:, s.K]*(s.wscale*s.dt)
        return torch.fft.ifft2(resample_hat(torch.stack([1j*ky*ph, -1j*kx*ph], 2), 4*s.Nc)).real
    def flow_map(s, V, N):
        """compose K midpoint sub-steps backward in time; returns departure points (B,N,N,2)"""
        B = V.shape[0]; X = grid_points(N, V.device, B); h = s.dt/s.K
        for k in range(s.K-1, -1, -1):
            v1 = sample_periodic(V[:, k], X, 'bilinear').permute(0, 2, 3, 1)
            v2 = sample_periodic(V[:, k], X - 0.5*h*v1, 'bilinear').permute(0, 2, 3, 1)
            X = X - h*v2
        return X
    def forward(s, w, nu):
        """w (B,N,N), nu (B,) -> next vorticity (B,N,N)"""
        N = w.shape[-1]; X = s.flow_map(s.velocities(w, nu), N)
        nd = 0.5*s.dt*nu*torch.exp(s.log_nu_fac)
        wa = sample_periodic(diffuse(w, nd)[:, None], X, 'bicubic' if s.cubic else 'bilinear')[:, 0]
        if s.forcing is not None:
            kf, al = s.forcing['kf'], s.forcing['alpha']; y = grid_points(N, w.device, 1)[..., 1]; d = math.exp(-al*s.dt)
            wa = d*wa + 0.5*s.dt*(-kf*torch.cos(kf*y) - d*kf*torch.cos(kf*X[..., 1]))
        if s.src is not None: wa = wa + resample(s.src, N)
        return diffuse(wa, nd)

class EulerFNO(nn.Module):
    def __init__(s, width=48, modes=32, layers=4):
        super().__init__(); s.net = FNO2d(1, 1, width, modes, layers)
    def forward(s, w, nu=None):
        return w + s.net(w[:, None])[:, 0]

class CoarseSolverMap(FlowMapNO):
    """No learning: a pseudo-spectral Navier-Stokes solver on the coarse Nc grid integrates the coarse-grained
    vorticity over dt; its time-dependent velocity gives the flow map that moves the fine field."""
    def __init__(s, dt, Nc=64, K=8, sub=2, forcing=None):
        super().__init__(dt, Nc, K, learn=False, forcing=forcing); s.sub = sub
    def velocities(s, w, nu=None):
        Nc, K = s.Nc, s.K; wh, kx, ky, k2, k2i = s.coarse(w); s.src = None
        mask = ((kx.abs() < Nc/3) & (ky.abs() < Nc/3)).to(wh.dtype); nuv = nu.reshape(-1, 1, 1); al = 0.0; fh = 0.0
        if s.forcing is not None:
            al = s.forcing['alpha']; y = torch.arange(Nc, device=w.device)*(2*math.pi/Nc)
            fh = torch.fft.fft2((-s.forcing['kf']*torch.cos(s.forcing['kf']*y))[None, :].expand(Nc, Nc))
        def rhs(wh):
            psi = wh*k2i; u = torch.fft.ifft2(1j*ky*psi).real; v = torch.fft.ifft2(-1j*kx*psi).real
            return -torch.fft.fft2(u*torch.fft.ifft2(1j*kx*wh).real + v*torch.fft.ifft2(1j*ky*wh).real)*mask - al*wh + fh
        if FIXED_SUB: sub = FIXED_SUB                  # set by b2d_timing.py --graph: no host sync, so the step can be captured in a CUDA graph
        else:
            umax = 1e-3 + float(torch.fft.ifft2(1j*ky*wh*k2i).real.abs().max() + torch.fft.ifft2(1j*kx*wh*k2i).real.abs().max())
            sub = max(s.sub, int(math.ceil(s.dt/(2*K)*umax/(0.4*2*math.pi/Nc))))
        h = s.dt/(K*2*sub); E = torch.exp(-nuv*k2*h/2); E2 = E*E; out = []
        def step(wh):
            a1 = rhs(wh); a2 = rhs(E*(wh+0.5*h*a1)); a3 = rhs(E*wh+0.5*h*a2); a4 = rhs(E2*wh+h*E*a3)
            return E2*wh + h/6*(E2*a1 + 2*E*(a2+a3) + a4)
        for k in range(K):
            for _ in range(sub): wh = step(wh)
            psi = wh*k2i; out.append(torch.stack([1j*ky*psi, -1j*kx*psi], 1))
            for _ in range(sub): wh = step(wh)
        return torch.fft.ifft2(resample_hat(torch.stack(out, 1), 4*Nc)).real
