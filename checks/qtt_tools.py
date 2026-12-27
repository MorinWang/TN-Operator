"""Shared helpers: GPU pseudo-spectral 2D NS (vorticity, periodic [0,2pi)^2) and QTT/TT-SVD bonds."""
import numpy as np, torch
dev = torch.device('cuda')  # run with CUDA_VISIBLE_DEVICES=1 (GPU 1 only)

def ns_decay(N, seed, T=2.0, nu=1e-3, kpeak=6.0, M=64, cfl=0.3):
    """Decaying 2D NS from a fixed band-limited initial field (M^2 modes, zero-padded to N^2)."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(M, 1.0/M); kx, ky = np.meshgrid(k, k, indexing='ij'); kk = np.hypot(kx, ky)
    amp = np.where(kk > 0, kk**2*np.exp(-(kk/kpeak)**2), 0)
    w0 = np.real(np.fft.ifft2(amp*np.exp(2j*np.pi*rng.random((M, M))))); w0 /= w0.std()
    W = np.fft.fftshift(np.fft.fft2(w0)); P = np.zeros((N, N), complex); o = (N-M)//2
    P[o:o+M, o:o+M] = W; wh = torch.tensor(np.fft.ifftshift(P)*(N/M)**2, dtype=torch.complex128, device=dev)
    k = torch.fft.fftfreq(N, 1.0/N, device=dev, dtype=torch.float64); kx, ky = torch.meshgrid(k, k, indexing='ij')
    k2 = kx**2+ky**2; k2i = torch.where(k2 == 0, torch.zeros_like(k2), 1.0/k2.clamp_min(1e-12))
    mask = ((kx.abs() < N/3) & (ky.abs() < N/3)).to(torch.float64)
    def vel(wh):
        psi = wh*k2i; return torch.fft.ifft2(1j*ky*psi).real, torch.fft.ifft2(-1j*kx*psi).real
    def rhs(wh):
        u, v = vel(wh); wx = torch.fft.ifft2(1j*kx*wh).real; wy = torch.fft.ifft2(1j*ky*wh).real
        return -torch.fft.fft2(u*wx+v*wy)*mask - nu*k2*wh
    u, v = vel(wh); umax = float(torch.sqrt(u**2+v**2).max()); dt = min(2e-3, cfl*(2*np.pi/N)/umax)
    nsteps = int(np.ceil(T/dt)); dt = T/nsteps
    for _ in range(nsteps):
        a = rhs(wh); b = rhs(wh+dt*a); wh = wh+0.5*dt*(a+b)
    return torch.fft.ifft2(wh).real.cpu().numpy()

def to_qtt(f, order='interleaved'):
    """N=2^L field -> QTT tensor. interleaved: L fused sites (x_k,y_k), d=4, coarse to fine."""
    L = int(round(np.log2(f.shape[0]))); t = f.reshape([2]*L + [2]*L)
    if order == 'interleaved':
        return t.transpose([a for k in range(L) for a in (k, L+k)]).reshape([4]*L)
    return t.reshape([2]*(2*L))

def tt_bonds(t, eps):
    """TT-SVD bonds at relative Frobenius error eps (split evenly over the n-1 cuts), on GPU."""
    T = torch.as_tensor(np.ascontiguousarray(t), dtype=torch.float64, device=dev); dims = T.shape; n = len(dims)
    delta = eps*float(torch.linalg.norm(T))/np.sqrt(n-1); bonds = []; Mx = T.reshape(dims[0], -1); r = 1
    for i in range(n-1):
        Mx = Mx.reshape(r*dims[i], -1); U, s, Vt = torch.linalg.svd(Mx, full_matrices=False)
        tail = torch.sqrt(torch.flip(torch.cumsum(torch.flip(s**2, [0]), 0), [0]))
        keep = max(1, int((tail > delta).sum())); bonds.append(keep); r = keep; Mx = s[:keep, None]*Vt[:keep]
    return bonds

def n_params(bonds, d):
    return sum(a*b*d for a, b in zip([1]+bonds, bonds+[1]))
