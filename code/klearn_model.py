"""Operator from cheap readings of f at time t to the stage densities (equivalently the stage potentials, phi_hat = -rho_hat/k^2)
of the next M small steps. The network works on a G x G periodic grid in x only, so it does not depend on the phase-space resolution.
  feats 'mom': moments of f (density, current, raw pressure tensor) and the stage-0 density; the output is added to the frozen field.
  feats 'lin': the same plus the linear-theory stage densities; the output is added to the linear-theory prediction.
  hist 1     : also the moments one long step earlier (with a flag when there is no earlier state).
Stage 0 is always the exact stage density of the scheme (a contraction of f), so the frozen field is the zero-output model."""
import math, torch, torch.nn as nn, torch.nn.functional as F
from klearn_common import *

class SpecConv(nn.Module):
    def __init__(s, w, m):
        super().__init__(); s.m = m; sc = 1/(w*w)
        s.w1 = nn.Parameter(sc*torch.randn(w, w, m, m, dtype=torch.cfloat)); s.w2 = nn.Parameter(sc*torch.randn(w, w, m, m, dtype=torch.cfloat))
    def forward(s, x):
        B, C, H, W = x.shape; m = s.m; xh = torch.fft.rfft2(x); out = torch.zeros(B, C, H, W//2+1, dtype=torch.cfloat, device=x.device)
        out[:, :, :m, :m] = torch.einsum('bixy,ioxy->boxy', xh[:, :, :m, :m], s.w1); out[:, :, -m:, :m] = torch.einsum('bixy,ioxy->boxy', xh[:, :, -m:, :m], s.w2)
        return torch.fft.irfft2(out, s=(H, W))

class FNO(nn.Module):
    """Fourier layers without positional features: equivariant to translations of the periodic box"""
    def __init__(s, cin, cout, width=64, modes=10, layers=4):
        super().__init__(); s.lift = nn.Conv2d(cin, width, 1); s.sc = nn.ModuleList([SpecConv(width, modes) for _ in range(layers)])
        s.pw = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(layers)]); s.p1 = nn.Conv2d(width, 2*width, 1); s.p2 = nn.Conv2d(2*width, cout, 1)
        nn.init.zeros_(s.p2.weight); nn.init.zeros_(s.p2.bias)
    def forward(s, x):
        x = s.lift(x)
        for a, b in zip(s.sc, s.pw): x = x + F.gelu(a(x) + b(x))
        return s.p2(F.gelu(s.p1(x)))

def modes_to_grid(c, G):
    """(..., NM) complex modes -> (..., G, G) real field"""
    mx, my = mode_table(c.device); A = torch.zeros(*c.shape[:-1], G, G, dtype=c.dtype, device=c.device); A[..., mx % G, my % G] = c
    return torch.fft.ifft2(A).real*G*G
def grid_to_modes(x):
    mx, my = mode_table(x.device); G = x.shape[-1]; return torch.fft.fft2(x)[..., mx % G, my % G]/(G*G)

class KModel(nn.Module):
    def __init__(s, M, feats='mom', hist=0, width=64, modes=10, layers=4, G=32):
        super().__init__(); s.M = M; s.feats = feats; s.hist = hist; s.G = G; s.cfg = dict(M=M, feats=feats, hist=hist, width=width, modes=modes, layers=layers, G=G)
        cin = 6 + 1 + 5 + 1 + (7 if hist else 0) + (M if feats == 'lin' else 0)
        s.net = FNO(cin, M, width, modes, layers); s.register_buffer('xs', torch.ones(cin)); s.register_buffer('os', torch.ones(M))
    def base(s, ball, gbg):
        return linear_response(ball, gbg, s.M) if s.feats == 'lin' else ball[:, :1].expand(-1, s.M, -1)
    def inputs(s, mom, ball, gbg, hmom=None, hflag=None):
        """mom (B,6,NM), ball (B,J,NM), gbg (B,J,NM) complex64; hmom (B,6,NM) moments one long step earlier, hflag (B,) 1 if present"""
        B = mom.shape[0]; G = s.G; z = torch.ones(NM, device=mom.device); z[NM//2] = 0
        a = torch.sqrt(((mom[:, 0].abs()**2)*z).sum(-1)) + 1e-9; ac = a[:, None, None]; base = s.base(ball, gbg)
        ch = [modes_to_grid(mom*z, G)/a[:, None, None, None], modes_to_grid(ball[:, :1]*z, G)/a[:, None, None, None], mom[:, 1:, NM//2].real[:, :, None, None].expand(-1, -1, G, G),
              (torch.log10(a) + 2)[:, None, None, None].expand(-1, 1, G, G)]
        if s.hist:
            hf = hflag.float()[:, None, None, None]; ch += [modes_to_grid(hmom*z, G)/a[:, None, None, None]*hf, hf.expand(-1, 1, G, G)]
        if s.feats == 'lin': ch.append(modes_to_grid((base - ball[:, :1])*z, G)/a[:, None, None, None])
        return torch.cat(ch, 1).float(), a, base
    def forward(s, mom, ball, gbg, hmom=None, hflag=None):
        """-> stage densities (B,M,NM) complex64 for the M small steps starting at the time of the readings"""
        x, a, base = s.inputs(mom, ball, gbg, hmom, hflag); out = s.net(x/s.xs[None, :, None, None])*s.os[None, :, None, None]
        z = torch.ones(NM, device=mom.device); z[NM//2] = 0; mask = torch.ones(s.M, device=mom.device); mask[0] = 0
        return base + grid_to_modes(out)*z*mask[None, :, None]*a[:, None, None]

def field_err2(rp, rt):
    """relative squared error of the electric field history, per sample: (B,M,NM) x2 -> (B,)"""
    mx, my = mode_table(rp.device); k2 = (k0*mx)**2 + (k0*my)**2; w = torch.where(k2 > 0, 1/k2.clamp_min(1e-12), torch.zeros_like(k2))
    return (((rp - rt).abs()**2)*w).sum((-1, -2))/((rt.abs()**2)*w).sum((-1, -2)).clamp_min(1e-30)

def e2e_terms(f, rp, rt, P):
    """f (B,N,N,N,N) at the start of the long step, predicted and true stage densities, arrival points P (B,npts,4).
    Returns per sample: squared error of f after the long step against the same map with the true fields, normalised (i) by the change
    the fields make at all (training loss, of order the squared field error) and (ii) by the norm of f (reported metric)."""
    ft = interp4(f, long_back(P, field_grid(rt))); fp = interp4(f, long_back(P, field_grid(rp)))
    f0 = interp4(f, long_back(P, torch.zeros(f.shape[0], rt.shape[1], 2, Ng, Ng, device=f.device)))
    num = ((fp - ft)**2).sum(1); return num/((ft - f0)**2).sum(1).clamp_min(1e-30), num/(ft**2).sum(1).clamp_min(1e-30)

def rand_points(B, n, dev, gen=None):
    u = torch.rand(B, n, 4, device=dev, generator=gen); return torch.cat([u[..., :2]*Lx, (u[..., 2:]*2 - 1)*vmax], -1)

def load_model(path, dev='cuda'):
    ck = torch.load(path, map_location=dev); m = KModel(**ck['cfg']).to(dev); m.load_state_dict(ck['state']); m.eval(); return m
