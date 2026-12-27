"""Shared pieces: data loading, spectral helpers on periodic [0,2pi)^2, periodic sampling, FNO."""
import glob, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
TWO_PI = 2*math.pi

def load_frames(d, stride=1, max_traj=None, mmap=False):
    fs = sorted(glob.glob(f'{d}/w_*.npy'))[:max_traj]
    return np.stack([np.load(f, mmap_mode='r' if mmap else None)[::stride] for f in fs])  # (traj,T,N,N)

def wavenumbers(N, dev):
    k = torch.fft.fftfreq(N, 1.0/N, device=dev); return torch.meshgrid(k, k, indexing='ij')

def resample_hat(Wh, M):
    """Fourier coefficients on an N grid -> M grid (truncate or zero-pad); Nyquist rows dropped."""
    N = Wh.shape[-1]; h = min(N, M)//2
    out = torch.zeros(*Wh.shape[:-2], M, M, dtype=Wh.dtype, device=Wh.device)
    out[..., :h, :h] = Wh[..., :h, :h]; out[..., :h, -h+1:] = Wh[..., :h, -h+1:]
    out[..., -h+1:, :h] = Wh[..., -h+1:, :h]; out[..., -h+1:, -h+1:] = Wh[..., -h+1:, -h+1:]
    return out*(M/N)**2

def resample(w, M):
    return torch.fft.ifft2(resample_hat(torch.fft.fft2(w), M)).real

def diffuse(w, nu_dt):
    """exp(nu*dt*Laplacian) w ; nu_dt: tensor (B,) or float"""
    N = w.shape[-1]; kx, ky = wavenumbers(N, w.device); k2 = kx**2 + ky**2
    nd = torch.as_tensor(nu_dt, device=w.device, dtype=w.dtype).reshape(-1, 1, 1)
    return torch.fft.ifft2(torch.fft.fft2(w)*torch.exp(-nd*k2)).real

def sample_periodic(f, X, mode='bicubic'):
    """f (B,C,N,N) on x_i = 2pi*i/N, array index [ix,iy]; X (B,H,W,2) physical (x,y) -> (B,C,H,W)"""
    N = f.shape[-1]; pad = 2
    fp = F.pad(f, (pad, pad, pad, pad), mode='circular')
    idx = torch.remainder(X, TWO_PI)*(N/TWO_PI)
    g = 2*(idx + pad)/(N + 2*pad - 1) - 1
    return F.grid_sample(fp, torch.stack([g[..., 1], g[..., 0]], -1), mode=mode, padding_mode='border', align_corners=True)

def grid_points(N, dev, B=1):
    x = torch.arange(N, device=dev, dtype=torch.float32)*(TWO_PI/N)
    X, Y = torch.meshgrid(x, x, indexing='ij'); return torch.stack([X, Y], -1)[None].expand(B, -1, -1, -1)

def rel_l2(a, b):
    return (torch.linalg.vector_norm(a-b, dim=(-2, -1))/torch.linalg.vector_norm(b, dim=(-2, -1)))

def enstrophy_spectrum(w):
    """radially binned |w_hat|^2 (B,N,N) -> (B, N//2)"""
    N = w.shape[-1]; kx, ky = wavenumbers(N, w.device); kk = torch.sqrt(kx**2+ky**2).round().long().clamp(max=N//2)
    P = (torch.fft.fft2(w).abs()**2/N**4).reshape(w.shape[0], -1)
    out = torch.zeros(w.shape[0], N//2+1, device=w.device, dtype=P.dtype)
    return out.index_add_(1, kk.reshape(-1), P)[:, :N//2]

class SpectralConv(nn.Module):
    def __init__(s, w, m):
        super().__init__(); s.m = m; sc = 1/(w*w)
        s.w1 = nn.Parameter(sc*torch.randn(w, w, m, m, dtype=torch.cfloat)); s.w2 = nn.Parameter(sc*torch.randn(w, w, m, m, dtype=torch.cfloat))
    def forward(s, x):
        B, C, H, W = x.shape; m = min(s.m, H//2); xh = torch.fft.rfft2(x)
        out = torch.zeros(B, C, H, W//2+1, dtype=torch.cfloat, device=x.device)
        out[:, :, :m, :m] = torch.einsum('bixy,ioxy->boxy', xh[:, :, :m, :m], s.w1[:, :, :m, :m])
        out[:, :, -m:, :m] = torch.einsum('bixy,ioxy->boxy', xh[:, :, -m:, :m], s.w2[:, :, :m, :m])
        return torch.fft.irfft2(out, s=(H, W))

class FNO2d(nn.Module):
    """Standard FNO: lift (input + 2 periodic coordinate features), L Fourier layers, project."""
    def __init__(s, cin, cout, width=32, modes=16, layers=4, zero_last=False):
        super().__init__(); s.lift = nn.Conv2d(cin+4, width, 1)
        s.sc = nn.ModuleList([SpectralConv(width, modes) for _ in range(layers)])
        s.pw = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(layers)])
        s.p1 = nn.Conv2d(width, 2*width, 1); s.p2 = nn.Conv2d(2*width, cout, 1)
        if zero_last: nn.init.zeros_(s.p2.weight); nn.init.zeros_(s.p2.bias)
    def forward(s, x):
        B, _, H, W = x.shape
        gx = torch.arange(H, device=x.device)*(TWO_PI/H); gy = torch.arange(W, device=x.device)*(TWO_PI/W)
        GX, GY = torch.meshgrid(gx, gy, indexing='ij')
        pos = torch.stack([GX.sin(), GX.cos(), GY.sin(), GY.cos()])[None].expand(B, -1, -1, -1)
        x = s.lift(torch.cat([x, pos], 1))
        for i, (a, b) in enumerate(zip(s.sc, s.pw)):
            x = a(x) + b(x)
            if i < len(s.sc)-1: x = F.gelu(x)
        return s.p2(F.gelu(s.p1(x)))
