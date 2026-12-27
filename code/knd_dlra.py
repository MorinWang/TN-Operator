"""Dynamical low-rank baseline for the Vlasov-Poisson runs of knd_vlasov.py and knd_spectral.py (how does the quantics tensor train compare with the established low-rank solver for kinetic plasma?).
The distribution is held as f(x, v) = sum_ij X_i(x) S_ij V_j(v), position split from velocity, with X and V on full grids
of N^d points and a fixed rank r, as in Einkemmer and Lubich, SIAM J. Sci. Comput. 40, B1330 (2018). It is advanced by the
symmetric projector-splitting integrator K(h/2) S(h/2) L(h) S(h/2) K(h/2) of Lubich and Oseledets. Every substep is exact
in Fourier space for a frozen field (phase shifts after an r x r diagonalisation), so there is no CFL limit. The field of
a step is frozen at its midpoint, predicted from the continuity equation, which keeps second order in h.
Same physics, box, initial condition, field (modes |m_q| <= Kc of the density) and diagnostics as knd_spectral.py:
    d_t f + v . grad_x f - E . grad_v f = 0,   E = -grad phi,   -lap phi = 1 - rho.
usage: python knd_dlra.py --tag ts_obl_d2_dlra_N128_r32 --d 2 --N 128 --rank 32 --test twostream --pert obl --alpha 1e-3 --steps 250"""
import argparse, json, math, os, time, itertools, numpy as np, torch

p = argparse.ArgumentParser()
p.add_argument('--tag', required=True); p.add_argument('--d', type=int, default=2); p.add_argument('--N', type=int, default=64)
p.add_argument('--rank', type=int, default=32)
p.add_argument('--test', default='twostream'); p.add_argument('--pert', default='obl'); p.add_argument('--alpha', type=float, default=1e-3)
p.add_argument('--k', type=float, default=None); p.add_argument('--v0', type=float, default=2.4); p.add_argument('--vmax', type=float, default=None)
p.add_argument('--dt', type=float, default=0.2, help='time between diagnostics, as in the other codes')
p.add_argument('--nsub', type=int, default=2, help='integrator steps per dt (h = dt/nsub)')
p.add_argument('--steps', type=int, default=250); p.add_argument('--Kc', type=int, default=8)
p.add_argument('--prec', default='f64'); p.add_argument('--out', default='/root/tnop/results/knd_d'); p.add_argument('--save_every', type=int, default=50)
p.add_argument('--ref', default=None, help='tag of a knd_spectral.py run with the same N: compare with its snapshots at the save steps')
p.add_argument('--hist', type=int, default=0, help='1: save the density modes of the midpoint field of every integrator step, for knd_replay.py')
p.add_argument('--ref_dir', default=None); p.add_argument('--ref_mult', type=int, default=1, help='steps of the reference run per dt of this run (4 for a reference with dt/4)'); p.add_argument('--seed', type=int, default=0)
a = p.parse_args(); dev = 'cuda'; torch.set_grad_enabled(False); torch.manual_seed(a.seed); t_start = time.time(); torch.set_num_threads(1)
if a.k is None: a.k = 0.5 if a.test == 'landau' else 0.2
if a.vmax is None: a.vmax = 6.0 if a.test == 'landau' else 7.0
d, N, r = a.d, a.N, a.rank; D = 2*d; Nd = N**d; assert r <= Nd
k0 = a.k/math.sqrt(d) if a.pert == 'diag' else a.k; Lx = 2*math.pi/k0; vmax = a.vmax; hx = Lx/N; dv = 2*vmax/N; Kc = a.Kc; h = a.dt/a.nsub
rdt = torch.float64 if a.prec == 'f64' else torch.float32; cdt = torch.complex128 if a.prec == 'f64' else torch.complex64
xs = torch.arange(N, device=dev, dtype=torch.float64)*hx; vs = -vmax + torch.arange(N, device=dev, dtype=torch.float64)*dv
kx = 2*math.pi*torch.fft.fftfreq(N, d=hx, dtype=torch.float64).to(dev); kv = 2*math.pi*torch.fft.fftfreq(N, d=dv, dtype=torch.float64).to(dev)
mi = torch.round(torch.fft.fftfreq(N, dtype=torch.float64)*N).long().to(dev)
cell = hx**d*dv**d; R = a.out; os.makedirs(f'{R}/slices', exist_ok=True); gd = tuple(range(d))

def ax(t, q, extra=1):
    s = [1]*(d+extra); s[q] = t.shape[0]; return t.view(s)
kxb = [ax(kx, q).to(rdt) for q in range(d)]; kvb = [ax(kv, q).to(rdt) for q in range(d)]; vb = [ax(vs, q).to(rdt) for q in range(d)]
kx0 = kx.clone(); kx0[N//2] = 0; kv0 = kv.clone(); kv0[N//2] = 0                 # derivative symbols with the Nyquist mode removed (real, antisymmetric)
Xg = torch.meshgrid(*[xs]*d, indexing='ij'); Vg = torch.meshgrid(*[vs]*d, indexing='ij')
def rot(A, M): return (A.reshape(-1, A.shape[-1]) @ M).reshape(A.shape[:-1] + (M.shape[1],))
def deriv(A, q, k):
    return torch.fft.ifft(1j*ax(k, q, A.dim()-d).to(A.dtype)*torch.fft.fft(A, dim=q), dim=q).real

# ---- initial condition f0 = feq(v) (1 + alpha pr(x)): rank one. The other r-1 basis functions are padding with zero weight
if a.test == 'landau': g = torch.exp(-sum(v*v for v in Vg)/2)
else: g = 0.5*(torch.exp(-(Vg[0]-a.v0)**2/2) + torch.exp(-(Vg[0]+a.v0)**2/2))*torch.exp(-sum((v*v for v in Vg[1:]), torch.zeros_like(Vg[0]))/2)
feq = (2*math.pi)**(-d/2)*g
if a.pert == 'sum': pr = sum(torch.cos(k0*x) for x in Xg)
elif a.pert == 'x1': pr = torch.cos(k0*Xg[0])
elif a.pert == 'diag': pr = torch.cos(k0*sum(Xg))
elif a.pert == 'mix': pr = sum(torch.cos(k0*x) for x in Xg) + (torch.cos(k0*sum(Xg)) if d > 1 else 0)
elif a.pert == 'obl': pr = torch.cos(k0*Xg[0]) + sum(torch.cos(k0*(Xg[0] + Xg[q])) for q in range(1, d))
elif a.pert == 'ob2': pr = torch.cos(k0*(Xg[0] + Xg[1]))
else: raise ValueError(a.pert)
cx = (1 + a.alpha*pr).reshape(-1); cv = feq.reshape(-1)
cols = [cx]; M = 1                                                               # low Fourier modes of the box, by shell
while len(cols) < r and M <= N//2 - 1:
    for m in itertools.product(range(-M, M+1), repeat=d):
        if max(abs(i) for i in m) != M or m < tuple(-i for i in m): continue      # one of m, -m
        ph = k0*sum(m[q]*Xg[q] for q in range(d)); cols += [torch.cos(ph).reshape(-1), torch.sin(ph).reshape(-1)]
    M += 1
B = torch.stack(cols[:r], 1)
if B.shape[1] < r: B = torch.cat([B, torch.randn(Nd, r - B.shape[1], device=dev, dtype=torch.float64)], 1)
X = torch.linalg.qr(B)[0]
def hermite(x, n):                                                               # Hermite functions psi_0..psi_{n-1}
    out = [math.pi**-0.25*torch.exp(-x*x/2)]
    if n > 1: out.append(math.sqrt(2.0)*x*out[0])
    for j in range(1, n-1): out.append(math.sqrt(2/(j+1))*x*out[j] - math.sqrt(j/(j+1))*out[j-1])
    return out
deg = 0; cols = [cv]
while len(cols) < r and deg < 40:
    H = [hermite(Vg[q], deg+1) for q in range(d)]
    for m in itertools.product(range(deg+1), repeat=d):
        if sum(m) == deg:
            c = H[0][m[0]]
            for q in range(1, d): c = c*H[q][m[q]]
            cols.append(c.reshape(-1))
    deg += 1
B = torch.stack(cols[:r], 1)
if B.shape[1] < r: B = torch.cat([B, torch.randn(Nd, r - B.shape[1], device=dev, dtype=torch.float64)], 1)
V = torch.linalg.qr(B)[0]
S = torch.outer(X.T @ cx, V.T @ cv); X = X.to(rdt); V = V.to(rdt); S = S.to(rdt); del B, cols
one = torch.ones(Nd, dtype=rdt, device=dev); vflat = [v.reshape(-1).to(rdt) for v in Vg]; v2 = sum(v*v for v in vflat)

# ---- density, field (as in knd_spectral.py)
Mm = torch.stack(torch.meshgrid(*[mi]*d, indexing='ij')); Kk = torch.stack(torch.meshgrid(*[kx]*d, indexing='ij')); K2 = (Kk**2).sum(0)
keep = (Mm.abs() <= Kc).all(0) & (K2 > 0); invK2 = torch.where(keep, 1/K2.clamp_min(1e-300), torch.zeros_like(K2))
mm_ = torch.arange(-Kc, Kc+1, device=dev); hidx = tuple((torch.cartesian_prod(*[mm_]*d).reshape(-1, d) % N).T); H = []
def save_hist():
    os.makedirs(f'{R}/hist', exist_ok=True); np.save(f'{R}/hist/{a.tag}_rhoh.npy', torch.stack(H).numpy())
def density(X, S, V): return (dv**d*(X.double() @ (S.double() @ (V.double().T @ one.double())))).reshape([N]*d)
def field(rho):
    rh = torch.fft.fftn(rho)/Nd; Eh = 1j*Kk*(rh*invK2)[None]
    E = (torch.fft.ifftn(Eh, dim=tuple(range(1, d+1)))*Nd).real
    return [E[q].to(rdt) for q in range(d)], float(0.5*Lx**d*((Eh.abs()**2).sum())), rh
def field_mid(X, S, V):
    """field of the density at the midpoint of the step: rho - (h/2) div j, with the current j of the low-rank state"""
    rho = density(X, S, V); SV = S.double() @ V.double().T
    for q in range(d):
        j = (dv**d*(X.double() @ (SV @ vflat[q].double()))).reshape([N]*d); rho = rho - 0.5*h*deriv(j, q, kx0)
    E, _, rh = field(rho)
    if a.hist: H.append(rh[hidx].cpu())
    return E

# ---- r x r coefficients and their diagonalisations
def eigh_cpu(M):                                                                  # r x r; the GPU routine can fail on repeated eigenvalues, then the CPU one is used
    if M.shape[0] >= 128:
        try: return torch.linalg.eigh(M)
        except Exception: pass
    lam, T = torch.linalg.eigh(M.cpu()); return lam.to(dev), T.to(dev)
def sym(C): lam, T = eigh_cpu(0.5*(C + C.T)); return lam, T.to(cdt)                   # C = T lam T^T
def asym(C): w, U = eigh_cpu(-0.5j*(C - C.T).to(cdt)); return w, U                       # C = U (i w) U^H
def coefV(V):
    Vg_ = V.reshape([N]*d + [r])
    return [sym(V.T @ (vflat[q][:, None]*V)) for q in range(d)], [asym(deriv(Vg_, q, kv0).reshape(Nd, r).T @ V) for q in range(d)]
def coefX(X, E):
    Xg_ = X.reshape([N]*d + [r])
    return [asym(deriv(Xg_, q, kx0).reshape(Nd, r).T @ X) for q in range(d)], [sym(X.T @ (E[q].reshape(-1)[:, None]*X)) for q in range(d)]
strang = [(q, 0.5) for q in range(d-1)] + [(d-1, 1.0)] + [(q, 0.5) for q in reversed(range(d-1))]

def Kstep(K, hh, C1, C2, E):
    """d_t K = - sum_q (D_xq K) C1_q + sum_q E_q (K C2_q)"""
    Kh = torch.fft.fftn(K.reshape([N]*d + [r]).to(cdt), dim=gd)
    for q in range(d): lam, T = C1[q]; Kh = rot(rot(Kh, T)*torch.exp(-0.5j*hh*kxb[q]*lam), T.T)
    K = torch.fft.ifftn(Kh, dim=gd)
    for q, c in strang: w, U = C2[q]; K = rot(rot(K, U)*torch.exp(1j*c*hh*E[q][..., None]*w), U.conj().T)
    Kh = torch.fft.fftn(K, dim=gd)
    for q in reversed(range(d)): lam, T = C1[q]; Kh = rot(rot(Kh, T)*torch.exp(-0.5j*hh*kxb[q]*lam), T.T)
    return torch.fft.ifftn(Kh, dim=gd).real.reshape(Nd, r)
def Lstep(L, hh, D2, D1):
    """d_t L = - sum_q v_q (L D2_q) + sum_q (D_vq L) D1_q"""
    Lh = torch.fft.fftn(L.reshape([N]*d + [r]).to(cdt), dim=gd)
    for q in range(d): lam, T = D1[q]; Lh = rot(rot(Lh, T)*torch.exp(0.5j*hh*kvb[q]*lam), T.T)
    L = torch.fft.ifftn(Lh, dim=gd)
    for q, c in strang: w, U = D2[q]; L = rot(rot(L, U)*torch.exp(-1j*c*hh*vb[q]*w), U.conj().T)
    Lh = torch.fft.fftn(L, dim=gd)
    for q in reversed(range(d)): lam, T = D1[q]; Lh = rot(rot(Lh, T)*torch.exp(0.5j*hh*kvb[q]*lam), T.T)
    return torch.fft.ifftn(Lh, dim=gd).real.reshape(Nd, r)
def Sstep(S, hh, D2, D1, C1, C2):
    """the backward substep d_t S = - sum_q (D2_q S C1_q + D1_q S C2_q)"""
    S = S.to(cdt)
    def P(S, q, c): w, U = D2[q]; lam, T = C1[q]; return U @ ((U.conj().T @ S @ T)*torch.exp(-1j*c*hh*w[:, None]*lam[None, :])) @ T.T
    def Q(S, q, c): lam, T = D1[q]; w, U = C2[q]; return T @ ((T.T @ S @ U)*torch.exp(-1j*c*hh*lam[:, None]*w[None, :])) @ U.conj().T
    fl = [(P, q) for q in range(d)] + [(Q, q) for q in range(d)]
    for f_, q in fl[:-1]: S = f_(S, q, 0.5)
    S = Q(S, d-1, 1.0)
    for f_, q in reversed(fl[:-1]): S = f_(S, q, 0.5)
    return S.real
def step(X, S, V):
    E = field_mid(X, S, V); C1, C2 = coefV(V)
    X, S = torch.linalg.qr(Kstep(X @ S, 0.5*h, C1, C2, E))
    D2, D1 = coefX(X, E); S = Sstep(S, 0.5*h, D2, D1, C1, C2)
    V, St = torch.linalg.qr(Lstep(V @ S.T, h, D2, D1)); S = St.T
    C1, C2 = coefV(V); S = Sstep(S, 0.5*h, D2, D1, C1, C2)
    X, S = torch.linalg.qr(Kstep(X @ S, 0.5*h, C1, C2, E))
    return X, S, V

# ---- diagnostics
track = {1: [[1]], 2: [[1, 0], [0, 1], [1, 1], [2, 0], [1, -1]], 3: [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 1, 1], [2, 0, 0]]}[d]
ref_dir = a.ref_dir or f'{R}/snap'
def ref_err(n):
    f_ = f'{ref_dir}/{a.ref}_s{n*a.ref_mult}.npy'
    if not a.ref or not os.path.exists(f_): return None
    F = np.load(f_, mmap_mode='r').reshape(Nd, Nd); num = den = 0.0; SV = (S.double() @ V.double().T); ch = max(1, int(2e8)//Nd)
    for i in range(0, Nd, ch):
        Fr = torch.from_numpy(np.ascontiguousarray(F[i:i+ch])).to(dev).double(); Fa = X[i:i+ch].double() @ SV
        num += float(((Fa - Fr)**2).sum()); den += float((Fr**2).sum())
    return math.sqrt(num/den)
log = dict(args=vars(a), N=N, d=d, D=D, state='dlra', rank=r, grid_points=float(N)**D, params=2*Nd*r + r*r, Lx=Lx, k0=k0, hx=hx, dv=dv, h=h, steps=[], sec=[], peak_GB=[])
out_json = f'{R}/{a.tag}.json'
for n in range(a.steps+1):
    E_, ee, rh = field(density(X, S, V)); sx = X.double().T @ one.double(); Sd = S.double(); Vd = V.double()
    rec = dict(step=n, t=n*a.dt, ee=ee, mass=float(sx @ Sd @ (Vd.T @ one.double()))*cell/Lx**d, l2=float(torch.linalg.norm(Sd))*math.sqrt(cell),
               ke=0.5*float(sx @ Sd @ (Vd.T @ v2.double()))*cell)
    rec['modes'] = [[float(rh[tuple(int(m) % N for m in t_)].real), float(rh[tuple(int(m) % N for m in t_)].imag)] for t_ in track]
    if n == 0: log['mass0'] = rec['mass']
    if n % a.save_every == 0:
        sv = torch.linalg.svdvals(Sd); rec['sv'] = [float(x) for x in sv/sv[0]]
        ns = min(N, 512); st_ = N//ns; Xs = X.reshape([N]*d + [r])[(slice(None),) + (0,)*(d-1)].double(); Vs = Vd.reshape([N]*d + [r])[(slice(None),) + (N//2,)*(d-1)]
        np.save(f'{R}/slices/{a.tag}_s{n}_xv.npy', (Xs @ Sd @ Vs.T)[::st_, ::st_].float().cpu().numpy())
        e_ = ref_err(n)
        if e_ is not None: rec['err_ref'] = e_
    if n < a.steps:
        torch.cuda.synchronize(); t0 = time.time(); torch.cuda.reset_peak_memory_stats()
        for _ in range(a.nsub): X, S, V = step(X, S, V)
        torch.cuda.synchronize(); log['sec'].append(time.time()-t0); log['peak_GB'].append(torch.cuda.max_memory_allocated()/2**30)
    log['steps'].append(rec); log['wall'] = time.time() - t_start
    if n % 5 == 0: print(json.dumps({k_: (float(f'{v_:.6g}') if isinstance(v_, float) else v_) for k_, v_ in rec.items() if k_ not in ('modes', 'sv')}), flush=True)
    if n % 25 == 0 or n == a.steps: json.dump(log, open(out_json, 'w'))
    if a.hist and H and (n % a.save_every == 0 or n == a.steps): save_hist()
    if not math.isfinite(ee) or ee > 1e12: break
log['wall'] = time.time() - t_start; log['finished'] = bool(len(log['steps']) == a.steps+1); json.dump(log, open(out_json, 'w'))
