"""Transport of a field stored as a QTT by a flow map given on a coarse grid, without ever forming the grid.
One step:  c_new(x) = (G_sigma * c)(X(x)),  X = backward flow map (K midpoint sub-steps through the K
velocity fields V), G_sigma = Gaussian of sqrt(2*kappa*dt) (diffusion, here about one cell wide).
c_new is evaluated only at the points requested by cross interpolation, so the cost depends on the bond
dimension and on L = log2 N, not on the N^2 grid points."""
import math, numpy as np, torch
from qtt import digits_from_xy, xy_from_digits, tt_cross, tt_cross_os, tt_round, tt_eval, tt_prefix, from_sites
from common import sample_periodic

def backtrace(V, X, dt):
    """V (K,2,Nv,Nv) float32, X (M,2) float64 physical -> departure points (M,2) float64"""
    K = V.shape[0]; h = dt/K
    def vel(k, P): return sample_periodic(V[k:k+1], P.float()[None, :, None, :], 'bilinear')[0, :, :, 0].T.double()
    for k in range(K-1, -1, -1):
        X = X - h*vel(k, X - 0.5*h*vel(k, X))
    return X

def prefix_vectors(cores, dg, chunk=None):
    return tt_prefix(cores, dg)

class Transporter:
    """holds the QTT of the current field in a form that gives cheap stencil evaluations"""
    def __init__(s, cores, sigma_cells, half=3):
        s.L = len(cores); s.N = 2**s.L; s.sig = sigma_cells; s.half = half; s.c32 = [c.float() for c in cores]
        T = s.c32[-3]
        for c in s.c32[-2:]: T = (T.reshape(-1, c.shape[0]) @ c.reshape(c.shape[0], -1))
        rp = s.c32[-3].shape[0]; T = T.reshape(rp, 2, 2, 2, 2, 2, 2).permute(0, 1, 3, 5, 2, 4, 6).reshape(rp, 64)   # (rp, lx*8+ly)
        s.S = T; rmax = max(c.shape[2] for c in s.c32[:-3]); s.chunk = max(2048, int(1.5e8/(rmax*rmax)))
    def values(s, Xd):
        """Gaussian-weighted stencil evaluation at departure points Xd (M,2) float64 physical"""
        N, L, h = s.N, s.L, s.half; dx = 2*math.pi/N; f = Xd/dx; i0 = torch.floor(f).long(); t = (f - i0).float()
        offs = torch.arange(-h+1, h+1, device=Xd.device)
        wx = torch.exp(-(t[:, 0:1]-offs)**2/(2*s.sig**2)); wx = wx/wx.sum(1, keepdim=True)
        wy = torch.exp(-(t[:, 1:2]-offs)**2/(2*s.sig**2)); wy = wy/wy.sum(1, keepdim=True)
        gx = i0[:, 0:1] + offs; gy = i0[:, 1:2] + offs                       # (M,S) global indices (unwrapped)
        bx0 = gx[:, 0:1] >> 3; by0 = gy[:, 0:1] >> 3; nb = N >> 3; M = Xd.shape[0]; S = 2*h
        blk = torch.stack([torch.remainder(bx0+ex, nb).expand(M, 1)[:, 0] for ex in (0, 1) for _ in (0, 1)], 1), \
              torch.stack([torch.remainder(by0+ey, nb).expand(M, 1)[:, 0] for _ in (0, 1) for ey in (0, 1)], 1)
        P = prefix_vectors(s.c32[:-3], digits_from_xy(blk[0].reshape(-1), blk[1].reshape(-1), L-3), s.chunk)   # (4M, rp)
        Bv = (P @ s.S).reshape(M, 4, 64)                                       # values on the four 8x8 blocks
        ex = (gx >> 3) - bx0; ey = (gy >> 3) - by0                             # (M,S) in {0,1}
        idx = ((ex[:, :, None]*2 + ey[:, None, :])*64 + (gx & 7)[:, :, None]*8 + (gy & 7)[:, None, :]).reshape(M, S*S)
        vals = torch.gather(Bv.reshape(M, 256), 1, idx).reshape(M, S, S)
        return torch.einsum('ma,mb,mab->m', wx, wy, vals).double()

def dns_backtrace(etas, X):
    """etas: list of backward displacement fields (2,Nm,Nm), latest first; X (M,2) float64"""
    for e in etas:
        X = X + sample_periodic(e[None], X.float()[None, :, None, :], 'bicubic')[0, :, :, 0].T.double()
    return X

def transport_step(cores, mapfun, sigma_cells, rank, J=None, sweeps=1, chi=None, scheme='os', eps=None, over=2.0):
    """one transport+diffusion step of the QTT field; mapfun: points (M,2) -> departure points.
    returns (new cores, J, evaluations)"""
    L = len(cores); N = 2**L; dx = 2*math.pi/N; tr = Transporter(cores, sigma_cells)
    def fun(dg):
        out = []
        for b in range(0, dg.shape[0], 262144):
            ix, iy = xy_from_digits(dg[b:b+262144]); X = torch.stack([ix, iy], 1).double()*dx
            out.append(tr.values(mapfun(X)))
        return torch.cat(out)
    if scheme == 'os':        # oversampled rows, least-squares cores; rank = number of columns
        new, J, nev = tt_cross_os(fun, L, [rank]*(L-1), J=J, sweeps=sweeps, dev=cores[0].device, over=over); new = tt_round(new, chi or rank, eps)
    else:
        new, J, nev = tt_cross(fun, L, [rank]*(L-1), J=J, sweeps=sweeps, dev=cores[0].device)
        if chi is not None and chi < rank: new = tt_round(new, chi)
    return new, J, nev
