"""Vlasov-Poisson with d space and d velocity dimensions (d = 1, 2, 3; phase-space dimension D = 2d), periodic in x.
  f_t + v.grad_x f - E.grad_v f = 0,   div E = 1 - rho      (electrons, uniform ion background, x in [0,Lx)^d, v in [-vmax,vmax)^d)
One step is the backward semi-Lagrangian Strang step of vlasov4d.py: half drift, kick, half drift, traced backwards from every
arrival point, then ONE multilinear interpolation of the old state at the departure point (2^D corners).
The field of the kick comes from the low Fourier modes |m_a| <= Kc of the density after the half drift; it is put on a coarse
Ng^d grid and sampled multilinearly. Dense and tensor-train runs share all of this, so their difference isolates the train.

state 'dense': the N^D array on the GPU (float32 by default), advanced in chunks.
state 'tt'   : a quantics tensor train rebuilt every step by cross interpolation with oversampled rows (qtt.tt_cross_os) from
               values f_old(departure point), then rounded (qtt.tt_round) and renormalised to the initial mass. The N^D grid
               is never formed. Density modes, mass, momentum, kinetic energy and the L2 norm are contractions of the train.
layout       : how the D*log2(N) index bits are grouped into sites.
               'fused' : one site per binary scale carrying one bit of every dimension (site dimension 2^D) - as in vlasov4d.py
               'pairs' : one chain per coordinate pair (x_a, v_a), chains in sequence; a site carries one bit of x_a and one of
                         v_a (site dimension 4). Any other grouping can be given as e.g. '03,14,25' (dimension numbers).
The 2^D corner values needed at one departure point share their coarse-scale prefixes (adding one to an index only changes
the bits below the lowest zero bit), so tt_interp evaluates them with about 2*L instead of 2^D * L matrix-vector products."""
import argparse, json, math, time, os, numpy as np, torch
from qtt import tt_cross_os, tt_round, tt_eval, maxvol_rows, rect_rows


# ------------------------------------------------------------------ layouts and tensor-train helpers (importable)
class Layout:
    def __init__(s, spec, d, L, dev='cuda'):
        D = 2*d
        if spec == 'fused': groups = [list(range(D))]
        elif spec == 'pairs': groups = [[q, d+q] for q in range(d)]
        else: groups = [[int(c) for c in g] for g in spec.split(',')]
        g = len(groups[0]); assert all(len(q) == g for q in groups) and sorted(sum(groups, [])) == list(range(D)), 'bad layout'
        s.spec, s.groups, s.g, s.dl, s.L, s.D, s.d, s.S = spec, groups, g, 2**g, L, D, d, len(groups)*L
        s.site_dims = torch.tensor([q for q in groups for _ in range(L)], device=dev)              # (S, g) dimension of each bit of a site
        s.site_sh = torch.tensor([L-1-j for _ in groups for j in range(L)], device=dev)          # (S,)  significance of the bits of a site
        s.qw = 1 << torch.arange(g-1, -1, -1, device=dev)
        s.bits = ((torch.arange(s.dl, device=dev)[:, None] >> torch.arange(g-1, -1, -1, device=dev)) & 1).double()   # (dl, g)
        s.bits_np = s.bits.cpu().numpy(); s.sh_np = s.site_sh.cpu().numpy()
    def digits(s, idx):
        """grid indices (M,D) -> site digits (M,S)"""
        return (((idx[:, s.site_dims] >> s.site_sh[None, :, None]) & 1)*s.qw).sum(-1)
    def index(s, dg):
        """site digits (M,S) -> grid indices (M,D)"""
        b = ((dg[:, :, None] >> torch.arange(s.g-1, -1, -1, device=dg.device)) & 1) << s.site_sh[None, :, None]
        return torch.zeros(dg.shape[0], s.D, dtype=torch.long, device=dg.device).index_add_(1, s.site_dims.reshape(-1), b.reshape(dg.shape[0], -1))
    def axis(s, a, j):
        """axis of bit level j (0 = most significant) of dimension a in the site-ordered binary tensor"""
        gi = [i for i, q in enumerate(s.groups) if a in q][0]; return (gi*s.L + j)*s.g + s.groups[gi].index(a)


def _natural_of_site(lay, s):
    """flat index in site order (digits, coarsest site first) -> flat index of the dense (N,)*D array"""
    dg = torch.stack([(s // lay.dl**(lay.S-1-k)) % lay.dl for k in range(lay.S)], 1); idx = lay.index(dg); N = 2**lay.L
    return sum(idx[:, q]*N**(lay.D-1-q) for q in range(lay.D))
def _site_of_natural(lay, n):
    N = 2**lay.L; dg = lay.digits(torch.stack([(n // N**(lay.D-1-q)) % N for q in range(lay.D)], 1))
    return sum(dg[:, k]*lay.dl**(lay.S-1-k) for k in range(lay.S))
def _regather(src, lay, fmap, chunk=2**21):
    out = torch.empty_like(src)
    for c0 in range(0, src.numel(), chunk): out[c0:c0+chunk] = src[fmap(lay, torch.arange(c0, min(c0+chunk, src.numel()), device=src.device))]
    return out


def to_sites(f, lay):
    """dense (N,)*D -> site-ordered array, shape (dl,)*S (flat (dl, -1) if S > 25). Done by index arithmetic in chunks:
    a permutation of D*L binary axes would exceed the 25 dimensions torch allows for 128^4 and 32^6."""
    t = _regather(f.reshape(-1), lay, _natural_of_site); return t.reshape([lay.dl]*lay.S) if lay.S <= 25 else t.reshape(lay.dl, -1)


def tt_to_dense(cores, lay):
    T = cores[0].reshape(lay.dl, -1)
    for c in cores[1:]: T = (T @ c.reshape(c.shape[0], -1)).reshape(-1, c.shape[2])
    return _regather(T.reshape(-1), lay, _site_of_natural).reshape([2**lay.L]*lay.D)


def tt_interp(cores, lay, i0, w0, w1):
    """sum over the 2^D corners b of prod_a (w1 if b_a else w0)[:, a] * T[(i0 + b) mod N]  for M points.
    i0 (M,D) long in [0,N); w0, w1 (M,D) in the dtype of the cores. Left vectors are shared between corners: at site j of a
    group only the carry patterns c contained in m_j = AND of the lower bits of i0 occur, and there the digit is bit_j XOR c.
    The sizes of all compacted lists are read back in one transfer, so a call costs one GPU synchronisation."""
    M = i0.shape[0]; dev = i0.device; ar = torch.arange(M, device=dev); L = lay.L; dl = lay.dl; sh = torch.arange(L-1, -1, -1, device=dev)
    sdv = torch.arange(dl, device=dev)[:, None]; arf = torch.arange(dl*M, device=dev); info = []; cnt = []
    for dims in lay.groups:
        g = len(dims); dg = torch.zeros(M, L, dtype=torch.long, device=dev); w = torch.ones(M, 1, dtype=w0.dtype, device=dev)
        for q, a_ in enumerate(dims):
            dg += ((i0[:, a_, None] >> sh) & 1) << (g-1-q)
            w = torch.stack([w*w0[:, a_, None], w*w1[:, a_, None]], 2).reshape(M, -1)
        m = torch.full((M, L), dl-1, dtype=torch.long, device=dev)
        for j in range(L-2, -1, -1): m[:, j] = m[:, j+1] & dg[:, j+1]
        info.append((dg, w, m)); cnt.append(torch.stack([(((dg[None, :, j] ^ sdv) & ~m[None, :, j]) == 0).sum(1) for j in range(L-1)]))
    cnt = torch.stack(cnt).cpu().numpy(); u = None; s0 = 0
    for gi, (dg, w, m) in enumerate(info):
        vec = pos_prev = None
        for j in range(L-1):
            G = cores[s0+j]; dj = dg[:, j]; c = dj[None] ^ sdv; ok = ((c & ~m[None, :, j]) == 0).reshape(-1); P = int(cnt[gi, j].sum())
            sel = torch.empty(P+1, dtype=torch.long, device=dev).scatter_(0, torch.where(ok, torch.cumsum(ok, 0) - 1, P), arf)[:P]
            pt = sel % M; cs = c.reshape(-1)[sel]; new = torch.empty(P, G.shape[2], dtype=G.dtype, device=dev)
            left = None if (j == 0 and u is None) else (u[pt] if j == 0 else vec[pos_prev[pt, cs & dj[pt]]]); o = 0
            for sd in range(dl):
                n = int(cnt[gi, j, sd])
                if n: new[o:o+n] = G[0, sd] if left is None else left[o:o+n] @ G[:, sd]
                o += n
            pos_prev = torch.zeros(M, dl, dtype=torch.long, device=dev); pos_prev[pt, cs] = torch.arange(P, device=dev); vec = new
        G = cores[s0+L-1]; dj = dg[:, L-1]; out = torch.zeros(M, G.shape[2], dtype=G.dtype, device=dev)
        for sd in range(dl):
            b = dj ^ sd; out += w[ar, b, None]*(vec[pos_prev[ar, b & dj]] @ G[:, sd])
        u = out; s0 += L
    return u[:, 0]


def tt_modes(cores, lay, phases):
    """sum_idx T[idx] exp(-i sum_a phases[m,a] idx_a) for a batch of phase vectors (Mm,D) -> (Mm,) complex128 (product states)"""
    cd = torch.complex128; v = torch.ones(phases.shape[0], 1, dtype=cd, device=cores[0].device)
    for s, c in enumerate(cores):
        ph = torch.exp(-1j*float(2**int(lay.site_sh[s]))*(phases[:, lay.site_dims[s]].double() @ lay.bits.T)); cc = c.to(cd); nv = 0
        for sd in range(lay.dl): nv = nv + ph[:, sd:sd+1]*(v @ cc[:, sd])
        v = nv
    return v[:, 0]


def _np(c): return c.detach().cpu().numpy().astype(np.float64) if torch.is_tensor(c) else c
def tt_params(cores): return int(sum(c.size if isinstance(c, np.ndarray) else c.numel() for c in cores))
def tt_bonds(cores): return [int(c.shape[2]) for c in cores[:-1]]


def tt_moments(cores, lay, a):
    """(sum T, sum idx_a T, sum idx_a^2 T) over the whole grid: the index is a sum over sites, so a bond-3 recursion does it (CPU)"""
    S_ = T_ = Q_ = None
    for s, c in enumerate(cores):
        c = _np(c); A1 = c.sum(1); dims = lay.groups[s // lay.L]
        if a in dims:
            wl = lay.bits_np[:, dims.index(a)]*float(2**int(lay.sh_np[s])); Aw = np.einsum('rsq,s->rq', c, wl); Aw2 = np.einsum('rsq,s->rq', c, wl*wl)
        else: Aw = Aw2 = np.zeros_like(A1)
        if S_ is None: S_, T_, Q_ = A1, Aw, Aw2
        else: Q_ = Q_ @ A1 + 2*T_ @ Aw + S_ @ Aw2; T_ = T_ @ A1 + S_ @ Aw; S_ = S_ @ A1
    return float(S_[0, 0]), float(T_[0, 0]), float(Q_[0, 0])


def tt_norm2(cores):
    E = np.ones((1, 1))
    for c in cores:
        c = _np(c); X = np.tensordot(E, c, (1, 0)); E = np.tensordot(c, X, ((0, 1), (0, 1)))
    return float(E[0, 0])


BIG = 3e8      # above this cost (small side squared times large side) a factorisation goes to the GPU
def _qr(A):
    if min(A.shape)**2*max(A.shape) < BIG: return np.linalg.qr(A)
    Q, R_ = torch.linalg.qr(torch.from_numpy(A).cuda()); return Q.cpu().numpy(), R_.cpu().numpy()
def _svd(A):
    if min(A.shape)**2*max(A.shape) < BIG:
        try: return np.linalg.svd(A, full_matrices=False)
        except np.linalg.LinAlgError: pass
    U, s, Vh = torch.linalg.svd(torch.from_numpy(A).cuda(), full_matrices=False); return U.cpu().numpy(), s.cpu().numpy(), Vh.cpu().numpy()


def cross_os(fun, S, ranks, J=None, sweeps=1, dev='cuda', seed=0, d=4, over=2.0, rcond=1e-6):
    """qtt.tt_cross_os (cross interpolation with oversampled rows and least-squares cores), same algorithm, with the index sets
    and the small factorisations on the CPU: on a shared GPU every read-back waits for a time slice, so one block costs one
    read-back here. fun receives the digits (M,S) on the GPU. Returns (cores as numpy arrays, J, evaluations)."""
    rng = np.random.default_rng(seed); nev = 0; u8 = np.uint8
    r = [1] + [min(ranks[k], d**(k+1), d**(S-1-k)) for k in range(S-1)] + [1]
    if J is None: J = [rng.integers(0, d, (r[k+1], S-1-k)) for k in range(S-1)]
    J = [np.asarray(j_).astype(u8) for j_ in J]
    for k in range(S-1):
        if J[k].shape[0] > r[k+1]: J[k] = J[k][:r[k+1]]
        elif J[k].shape[0] < r[k+1]: J[k] = np.concatenate([J[k], rng.integers(0, d, (r[k+1]-J[k].shape[0], S-1-k)).astype(u8)])
    J = J + [np.zeros((1, 0), u8)]; sv = np.arange(d, dtype=u8)
    def block(Ik, Jk):
        nonlocal nev
        a, b = Ik.shape[0], Jk.shape[0]; kk = Ik.shape[1]; dg = np.empty((a, d, b, S), u8)
        dg[..., :kk] = Ik[:, None, None, :]; dg[..., kk] = sv[None, :, None]; dg[..., kk+1:] = Jk[None, None, :, :]; nev += a*d*b
        return fun(torch.from_numpy(dg.reshape(a*d*b, S)).pin_memory().to(dev, non_blocking=True).long()).reshape(a, d, b).cpu().numpy()
    def rows_of(Ik, p): return np.concatenate([Ik[p // d], (p % d)[:, None].astype(u8)], 1)
    for _ in range(sweeps):
        I = [np.zeros((1, 0), u8)]
        for k in range(S-1):                                   # square row sets, only to refresh the columns
            C = block(I[k], J[k]); a, _, b = C.shape; Q, _ = _qr(C.reshape(a*d, b)); p, _ = maxvol_rows(Q); I.append(rows_of(I[k], p))
        for k in range(S-2, -1, -1):
            C = block(I[k+1], J[k+1]); a, _, b = C.shape; Q, _ = _qr(np.ascontiguousarray(C.reshape(a, d*b).T)); p, _ = maxvol_rows(Q)
            J[k] = np.concatenate([(p // b)[:, None].astype(u8), J[k+1][p % b]], 1)
    I = [np.zeros((1, 0), u8)]; cores = []
    for k in range(S-1):                                       # build with oversampled rows
        C = block(I[k], J[k]); a, _, b = C.shape; Cm = C.reshape(a*d, b)
        Q, _ = _qr(Cm); m = min(a*d, max(b, int(round(over*b)))); p = rect_rows(Q, m)
        cores.append((Cm @ np.linalg.pinv(Cm[p], rcond=rcond)).reshape(a, d, len(p))); I.append(rows_of(I[k], p))
    cores.append(block(I[S-1], J[S-1]).astype(np.float64))
    return cores, J[:-1], nev


def round_np(cores, chi, eps=None):
    """qtt.tt_round on numpy cores: QR sweep to the right, truncated SVD sweep to the left (at most chi values per bond; with eps
    the tail below eps * norm / sqrt(S-1) is dropped)."""
    cs = [c.copy() for c in cores]; S = len(cs)
    for k in range(S-1):
        r0, d, r1 = cs[k].shape; Q, Rm = _qr(cs[k].reshape(r0*d, r1)); cs[k] = Q.reshape(r0, d, -1); cs[k+1] = np.tensordot(Rm, cs[k+1], (1, 0))
    delta = 0.0 if eps is None else eps*float(np.linalg.norm(cs[-1]))/np.sqrt(S-1)
    for k in range(S-1, 0, -1):
        r0, d, r1 = cs[k].shape; U, sg, Vh = _svd(cs[k].reshape(r0, d*r1)); tail = np.sqrt(np.cumsum(sg[::-1]**2))[::-1]
        keep = min(chi, len(sg)) if eps is None else max(1, min(chi, int((tail > delta).sum())))
        cs[k] = Vh[:keep].reshape(keep, d, r1); cs[k-1] = np.tensordot(cs[k-1], U[:, :keep]*sg[:keep], (2, 0))
    return cs


def to_gpu(cores, dev='cuda', dtype=torch.float64):
    """numpy cores -> GPU cores with one transfer"""
    flat = torch.from_numpy(np.concatenate([c.ravel() for c in cores])).to(dev).to(dtype); out = []; o = 0
    for c in cores: out.append(flat[o:o+c.size].reshape(c.shape)); o += c.size
    return out


def tt_svd_lay(t, lay, tol=1e-7, cap=4096, chunk=2**26):
    """Singular values of every unfolding of a site-ordered array t = to_sites(f, lay) (sequential SVD with a tight truncation).
    Each unfolding goes through the Gram matrix of its small side in float64, accumulated in chunks. Returns (list of arrays, norm)."""
    dl, S = lay.dl, lay.S; M = t.reshape(dl, -1); del t; r = 1; svs = []; nrm = None
    for k in range(S-1):
        M = M.reshape(r*dl, -1); wide = M.shape[0] <= M.shape[1]; n_ = min(M.shape); G = torch.zeros(n_, n_, dtype=torch.float64, device=M.device)
        cc = max(1, chunk//n_)                                   # chunk elements (float64) per Gram update
        if wide:
            for c0 in range(0, M.shape[1], cc):
                Mc = M[:, c0:c0+cc].double(); G += Mc @ Mc.T; del Mc
        else:
            for c0 in range(0, M.shape[0], cc):
                Mc = M[c0:c0+cc].double(); G += Mc.T @ Mc; del Mc
        ev, U = torch.linalg.eigh(G); ev = ev.flip(0).clamp_min(0); U = U.flip(1); sv = ev.sqrt()
        if nrm is None: nrm = float(ev.sum().sqrt())
        keep = max(1, min(cap, int((sv > tol*sv[0]).sum()))); svs.append(sv[:keep].cpu().numpy())
        if wide:
            Ut = U[:, :keep].T.to(M.dtype); out = torch.empty(keep, M.shape[1], dtype=M.dtype, device=M.device)
            for c0 in range(0, M.shape[1], cc): out[:, c0:c0+cc] = Ut @ M[:, c0:c0+cc]
            M = out; del out
        else: M = (sv[:keep, None]*U[:, :keep].T).to(M.dtype)
        r = keep
    return svs, nrm


def bonds_for(svs, nrm, eps):
    """bond dimensions tt_round would keep at relative tolerance eps (tail below eps*norm/sqrt(S-1) dropped)"""
    out = []
    for sv in svs:
        tail = np.sqrt(np.cumsum(sv[::-1]**2))[::-1]; out.append(max(1, int((tail > eps*nrm/math.sqrt(len(svs))).sum())))
    return out


# ------------------------------------------------------------------ the solver
def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--d', type=int, required=True); p.add_argument('--N', type=int, required=True); p.add_argument('--state', default='tt')
    p.add_argument('--test', default='landau'); p.add_argument('--pert', default='sum'); p.add_argument('--alpha', type=float, default=0.01)
    p.add_argument('--k', type=float, default=None); p.add_argument('--v0', type=float, default=2.4); p.add_argument('--vmax', type=float, default=None)
    p.add_argument('--dt', type=float, default=0.1); p.add_argument('--steps', type=int, default=300)
    p.add_argument('--layout', default='fused'); p.add_argument('--rank', type=int, default=64); p.add_argument('--chi', type=int, default=64)
    p.add_argument('--eps', type=float, default=1e-6); p.add_argument('--rcond', type=float, default=1e-6); p.add_argument('--over', type=float, default=2.0)
    p.add_argument('--grow', type=int, default=64, help='largest rise of a cross rank in one step. 8 (as in vlasov4d.py) is too slow for the pairs layout: the bond between two pairs starts near 1 and has to jump after the first step (16^6 two-stream test: 42 per cent error of the perturbation after one step with 8, 2 per cent with 64)')
    p.add_argument('--sweeps', type=int, default=1); p.add_argument('--renorm', type=int, default=1)
    p.add_argument('--Kc', type=int, default=8); p.add_argument('--Ng', type=int, default=None); p.add_argument('--prec', default='f64')
    p.add_argument('--dense_prec', default='f32'); p.add_argument('--tag', required=True); p.add_argument('--ref', default=None)
    p.add_argument('--save_every', type=int, default=50); p.add_argument('--snap', type=int, default=1); p.add_argument('--out', default='/root/tnop/results/knd')
    p.add_argument('--mem', type=float, default=2.0, help='GB budget for one evaluation chunk'); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--interp', default='linear', help="'linear': multilinear (2 points per axis); 'cubic': tensor-product cubic Lagrange (4 points per axis, 4^D values; tensor train only)")
    p.add_argument('--hist', type=int, default=0, help='1: save the density modes after the half drift of every step (the history of the field), for knd_replay.py')
    p.add_argument('--post', type=int, default=0, help='1: only compare the saved trains with the snapshots of --ref')
    p.add_argument('--linalg', default='cpu', help="'cpu': cross_os / round_np of this file; 'shared': qtt.tt_cross_os / qtt.tt_round on the GPU")
    a = p.parse_args(argv)
    if a.k is None: a.k = 0.5 if a.test == 'landau' else 0.2
    if a.vmax is None: a.vmax = 6.0 if a.test == 'landau' else 7.0
    return a


def main(argv=None):
    a = get_args(argv); dev = 'cuda'; torch.set_grad_enabled(False); torch.manual_seed(a.seed)
    d = a.d; D = 2*d; N = a.N; L = int(round(math.log2(N))); assert 2**L == N and d in (1, 2, 3)
    R = a.out; os.makedirs(f'{R}/snap', exist_ok=True); os.makedirs(f'{R}/slices', exist_ok=True)
    k0 = a.k/math.sqrt(d) if a.pert == 'diag' else a.k; Lx = 2*math.pi/k0; vmax = a.vmax; hx = Lx/N; dv = 2*vmax/N; dt = a.dt; Kc = a.Kc
    Ng = a.Ng or {1: 1024, 2: 256, 3: 128}[d]; cell = hx**d*dv**d; lay = Layout(a.layout, d, L, dev)
    edt = torch.float64 if a.prec == 'f64' else torch.float32; fdt = torch.float64 if a.dense_prec == 'f64' else torch.float32

    def phys(idx):
        idx = idx.double(); return torch.cat([idx[:, :d]*hx, -vmax + idx[:, d:]*dv], 1)
    def feq(P):
        v = P[:, d:]
        if a.test == 'landau': g = torch.exp(-(v**2).sum(1)/2)
        else: g = 0.5*(torch.exp(-(v[:, 0]-a.v0)**2/2) + torch.exp(-(v[:, 0]+a.v0)**2/2))*torch.exp(-(v[:, 1:]**2).sum(1)/2)
        return (2*math.pi)**(-d/2)*g
    def f0(P):
        x = P[:, :d]
        if a.pert == 'sum': pr = torch.cos(k0*x).sum(1)
        elif a.pert == 'x1': pr = torch.cos(k0*x[:, 0])
        elif a.pert == 'diag': pr = torch.cos(k0*x.sum(1))
        elif a.pert == 'mix': pr = torch.cos(k0*x).sum(1) + (torch.cos(k0*x.sum(1)) if d > 1 else 0)
        elif a.pert == 'obl': pr = torch.cos(k0*x[:, 0]) + sum(torch.cos(k0*(x[:, 0] + x[:, q])) for q in range(1, d))
        elif a.pert == 'ob2': pr = torch.cos(k0*(x[:, 0] + x[:, 1]))
        else: raise ValueError(a.pert)
        return feq(P)*(1 + a.alpha*pr)

    # ---- low modes and field
    mm = torch.arange(-Kc, Kc+1, device=dev); mvec = torch.cartesian_prod(*[mm]*d).reshape(-1, d); kv = k0*mvec.double(); k2 = (kv**2).sum(1)
    inv = torch.where(k2 > 0, 1/k2.clamp_min(1e-12), torch.zeros_like(k2)); izero = int((mvec.abs().sum(1) == 0).nonzero()[0, 0])
    track = {1: [[1], [2], [3], [4]], 2: [[1, 0], [0, 1], [1, 1], [2, 0], [1, -1]], 3: [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 1, 1], [2, 0, 0]]}[d]
    itrack = [int((mvec == torch.tensor(t_, device=dev)).all(1).nonzero()[0, 0]) for t_ in track]
    def field(rho_hat):
        """density coefficients on the modes mvec -> (E on the Ng^d grid, flattened (d, Ng^d); electric energy)"""
        Eh = 1j*kv*(rho_hat*inv)[:, None]; A = torch.zeros([d] + [Ng]*d, dtype=torch.complex128, device=dev)
        A[(slice(None),) + tuple((mvec % Ng).T)] = Eh.T
        return (torch.fft.ifftn(A, dim=tuple(range(1, d+1)))*Ng**d).real.reshape(d, -1).contiguous(), float(0.5*Lx**d*(Eh.abs()**2).sum())
    def sample_E(Eg, X):
        M = X.shape[0]; gq = torch.remainder(X, Lx)*(Ng/Lx); i0 = torch.floor(gq); t = gq - i0; i0 = torch.remainder(i0.long(), Ng)
        fl = torch.zeros(M, 1, dtype=torch.long, device=dev); w = torch.ones(M, 1, dtype=torch.float64, device=dev)
        for q in range(d):
            fl = (fl[:, :, None]*Ng + torch.stack([i0[:, q], torch.remainder(i0[:, q]+1, Ng)], 1)[:, None, :]).reshape(M, -1)
            w = (w[:, :, None]*torch.stack([1-t[:, q], t[:, q]], 1)[:, None, :]).reshape(M, -1)
        return (Eg[:, fl]*w).sum(-1).T
    def backmap(P, Eg):
        """arrival points (M,D) -> departure positions and velocities: half drift, kick, half drift, backwards in time"""
        X1 = P[:, :d] - 0.5*dt*P[:, d:]; V = P[:, d:] + dt*sample_E(Eg, X1)
        return X1 - 0.5*dt*V, V
    def interp_data(X0, V):
        """base corner (M,D) and the weights of the lower and upper corner per dimension; outside the velocity box f = 0"""
        gx = torch.remainder(X0, Lx)/hx; ix = torch.floor(gx); tx = gx - ix; ix = torch.remainder(ix.long(), N)
        gv = (V + vmax)/dv; iv = torch.floor(gv); tv = gv - iv; iv = iv.long(); lo = (iv >= 0) & (iv <= N-1); hi = (iv >= -1) & (iv <= N-2)
        return torch.cat([ix, torch.remainder(iv.clamp(-1, N), N)], 1), torch.cat([1-tx, (1-tv)*lo], 1), torch.cat([tx, tv*hi], 1)
    def lag4(t):
        """cubic Lagrange weights of the points -1, 0, 1, 2 for 0 <= t < 1"""
        return [-t*(t-1)*(t-2)/6, (t+1)*(t-1)*(t-2)/2, -(t+1)*t*(t-2)/2, (t+1)*t*(t-1)/6]
    def tt_interp_cubic(ce, X0, V):
        """tensor-product cubic interpolation as a sum of 2^D two-point evaluations: along each axis the four points -1, 0, 1, 2
        split into the pairs (-1, 0) and (1, 2), and every choice of pair per axis is one call of tt_interp with its own base and weights"""
        gx = torch.remainder(X0, Lx)/hx; ix = torch.floor(gx); tx = gx - ix; ix = ix.long()
        gv = (V + vmax)/dv; iv = torch.floor(gv); tv = gv - iv; iv = iv.long()
        Wx = lag4(tx); Wv = lag4(tv); out = 0
        for pat in range(2**D):
            base, wl, wh = [], [], []
            for q in range(D):
                hi_ = (pat >> q) & 1; o0 = -1 + 2*hi_
                if q < d: base.append(torch.remainder(ix[:, q] + o0, N)); wl.append(Wx[2*hi_][:, q]); wh.append(Wx[2*hi_+1][:, q])
                else:
                    j = iv[:, q-d] + o0; ok0 = (j >= 0) & (j <= N-1); ok1 = (j+1 >= 0) & (j+1 <= N-1)
                    base.append(torch.remainder(j.clamp(-1, N), N)); wl.append(Wv[2*hi_][:, q-d]*ok0); wh.append(Wv[2*hi_+1][:, q-d]*ok1)
            out = out + tt_interp(ce, lay, torch.stack(base, 1), torch.stack(wl, 1).to(edt), torch.stack(wh, 1).to(edt)).double()
        return out
    def phases(s):
        return torch.cat([kv*hx, kv*s*dv], 1), torch.exp(1j*s*vmax*kv.sum(1))*(dv**d/N**d)

    # ---- dense state
    CH = 2**20 if D == 6 else 2**22
    def unravel(fl): return torch.stack([(fl // N**(D-1-q)) % N for q in range(D)], 1)
    def dense_init():
        f = torch.empty(N**D, dtype=fdt, device=dev)
        for b0 in range(0, N**D, CH): f[b0:b0+CH] = f0(phys(unravel(torch.arange(b0, min(b0+CH, N**D), device=dev)))).to(fdt)
        return f.reshape([N]*D)
    def dense_interp(flat, i0, w0, w1):
        M = i0.shape[0]; fl = torch.zeros(M, 1, dtype=torch.long, device=dev); w = torch.ones(M, 1, dtype=fdt, device=dev)
        for q in range(D):
            fl = (fl[:, :, None]*N + torch.stack([i0[:, q], torch.remainder(i0[:, q]+1, N)], 1)[:, None, :]).reshape(M, -1)
            w = (w[:, :, None]*torch.stack([w0[:, q], w1[:, q]], 1)[:, None, :]).reshape(M, -1)
        return (flat[fl]*w).sum(1)
    def dense_step(f, Eg):
        out = torch.empty(N**D, dtype=fdt, device=dev); flat = f.reshape(-1)
        for b0 in range(0, N**D, CH):
            X0, V = backmap(phys(unravel(torch.arange(b0, min(b0+CH, N**D), device=dev))), Eg); i0, w0, w1 = interp_data(X0, V)
            out[b0:b0+CH] = dense_interp(flat, i0, w0.to(fdt), w1.to(fdt))
        return out.reshape([N]*D)
    xs = torch.arange(N, device=dev).double()*hx; vs = -vmax + torch.arange(N, device=dev).double()*dv
    def dense_modes(f, s):
        cd = torch.complex128
        if d == 1: return ((torch.exp(-1j*k0*mm.double()[:, None]*xs[None]) @ f.to(cd))*torch.exp(-1j*k0*s*mm.double()[:, None]*vs[None])).sum(1)*(dv/N)
        T = torch.exp(-1j*k0*mm.double()[:, None, None]*(xs[None, :, None] + s*vs[None, None, :]))      # (K, x, v)
        if d == 1: pass
        elif d == 2:
            g_ = sum(torch.einsum('kv,bvd->kbd', T[:, i], f[i].to(cd)) for i in range(N)); r = torch.einsum('lbd,kbd->kl', T, g_)
        else:
            g_ = sum(torch.einsum('kv,abvcd->kabcd', T[:, i], f[i].to(cd)) for i in range(N))
            r = torch.einsum('mbd,klbd->klm', T, torch.einsum('lac,kabcd->klbd', T, g_))
        return r.reshape(-1)*(dv**d/N**d)
    def dense_diag(f):
        marg = torch.zeros(d, N, dtype=torch.float64, device=dev); s2 = 0.0; cb = max(1, 2**25 // N**(D-1))
        for i in range(0, N, cb):
            fi = f[i:i+cb].double(); s2 += float((fi*fi).sum())
            for q in range(d): marg[q] += fi.sum(dim=[x for x in range(D) if x != d+q])
        return dict(mass=float(marg[0].sum())*cell/Lx**d, l2=math.sqrt(s2*cell), mom=[float((marg[q]*vs).sum())*cell for q in range(d)],
                    ke=0.5*sum(float((marg[q]*vs*vs).sum()) for q in range(d))*cell)
    def tt_diag(cores):
        mom, ke = [], 0.0
        for q in range(d):
            S_, T_, Q_ = tt_moments(cores, lay, d+q); mom.append((-vmax*S_ + dv*T_)*cell); ke += 0.5*(vmax**2*S_ - 2*vmax*dv*T_ + dv**2*Q_)*cell
        return dict(mass=S_*cell/Lx**d, l2=math.sqrt(max(tt_norm2(cores), 0.0)*cell), mom=mom, ke=ke)

    # ---- slices and comparison with a dense reference
    ns = min(N, 512); sub = torch.arange(ns, device=dev)*(N//ns)
    def slice_idx(ix, iv):
        IX, IV = torch.meshgrid(ix, iv, indexing='ij'); idx = torch.zeros(IX.numel(), D, dtype=torch.long, device=dev)
        idx[:, 0] = IX.reshape(-1); idx[:, d] = IV.reshape(-1); idx[:, d+1:] = N//2
        return idx
    def evalpts(cores, idx):
        c32 = [c.float() for c in cores]; return tt_eval(c32, lay.digits(idx), chunk=max(1024, int(2e8/max(max(tt_bonds(cores)), 8)**2)))
    def save_slices(n, getter):
        np.save(f'{R}/slices/{a.tag}_s{n}_xv.npy', getter(slice_idx(sub, sub)).reshape(ns, ns).float().cpu().numpy())
        if N > 512:      # native-resolution window, 512 x 512 points, around x = Lx/2 and v_1 = 2 (landau) or 0 (two-stream)
            vc = int(((2.0 if a.test == 'landau' else 0.0) + vmax)/dv); w_ = torch.arange(512, device=dev)
            np.save(f'{R}/slices/{a.tag}_s{n}_xvzoom.npy', getter(slice_idx(N//2 - 256 + w_, vc - 256 + w_)).reshape(512, 512).float().cpu().numpy())
    def compare(cores, n, rec):
        fn = f'{R}/snap/{a.ref}_s{n}.npy'
        if not os.path.exists(fn): return
        ref = np.load(fn); Nr = ref.shape[0]; st = N//Nr
        if Nr == N and N**D <= 3e8:
            r_ = torch.from_numpy(ref).to(dev); q_ = tt_to_dense([c.float() for c in cores], lay); rec['err_kind'] = 'all grid points'
            e_ = torch.cat([feq(phys(unravel(torch.arange(b0, min(b0+CH, N**D), device=dev)))).float() for b0 in range(0, N**D, CH)]).reshape(r_.shape)
        else:
            g_ = torch.Generator().manual_seed(1); idx = torch.randint(0, Nr, (4000000, D), generator=g_)
            r_ = torch.from_numpy(ref[tuple(idx.T.numpy())]).to(dev).double(); idx = idx.to(dev)*st; q_ = evalpts(cores, idx).double()
            e_ = feq(phys(idx)); rec['err_kind'] = f'4e6 random points of the {Nr}^{D} reference grid'
        nd_ = float(torch.linalg.vector_norm(q_ - r_, dtype=torch.float64)); rec['err_vs_dense'] = nd_/float(torch.linalg.vector_norm(r_, dtype=torch.float64))
        rec['err_vs_dense_pert'] = nd_/float(torch.linalg.vector_norm(r_ - e_, dtype=torch.float64))

    # ---- run
    log = dict(args=vars(a), N=N, d=d, D=D, grid_points=float(N)**D, Lx=Lx, k0=k0, hx=hx, dv=dv, Ng=Ng, sites=lay.S, site_dim=lay.dl, tracked_modes=track, steps=[])
    out_json = f'{R}/{a.tag}.json'; J = None; t_start = time.time(); shared = a.linalg == 'shared'
    def build(fun, ranks, J, sweeps):
        """cross interpolation, rounding -> (numpy cores, J, evaluations)"""
        if shared:
            c_, J, nev = tt_cross_os(fun, lay.S, ranks, J=J, sweeps=sweeps, dev=dev, d=lay.dl, over=a.over, rcond=a.rcond)
            return [_np(c) for c in tt_round(c_, a.chi, a.eps)], J, nev
        c_, J, nev = cross_os(fun, lay.S, ranks, J=J, sweeps=sweeps, dev=dev, d=lay.dl, over=a.over, rcond=a.rcond)
        return round_np(c_, a.chi, a.eps), J, nev
    if a.post:           # no time stepping: compare the saved trains of this tag with the reference snapshots and update the JSON
        log = json.load(open(out_json))
        for rec in log['steps']:
            fn = f'{R}/snap/{a.tag}_s{rec["step"]}_tt.npz'
            if os.path.exists(fn):
                z = np.load(fn); compare(to_gpu([z[k_] for k_ in z.files]), rec['step'], rec)
                if 'err_vs_dense' in rec: print(rec['step'], rec['err_vs_dense'], rec['err_vs_dense_pert'], flush=True)
        log['ref'] = a.ref; json.dump(log, open(out_json, 'w')); return
    if a.state == 'dense': f = dense_init()
    else:
        t0 = time.time(); g_ = torch.Generator().manual_seed(a.seed); nb = max(a.rank, 64)      # starting columns from points in the bulk of f0
        def bulk(n_):
            vb = torch.randn(n_, d, generator=g_)
            if a.test == 'twostream': vb[:, 0] += a.v0*(2*torch.randint(0, 2, (n_,), generator=g_) - 1)
            return torch.cat([torch.randint(0, N, (n_, d), generator=g_), ((vb + vmax)/dv).round().long().clamp(0, N-1)], 1).to(dev)
        db = lay.digits(bulk(nb)); J0 = [db[:, k+1:] if shared else db[:, k+1:].cpu().numpy() for k in range(lay.S-1)]
        cores, J, nev = build(lambda dg: f0(phys(lay.index(dg))), [a.rank]*(lay.S-1), J0, 3); cg = to_gpu(cores)
        ic = torch.cat([bulk(100000), torch.randint(0, N, (100000, D), generator=g_).to(dev)]); ex = f0(phys(ic)); ap = tt_eval(cg, lay.digits(ic), chunk=16384)
        log['ic_err'] = float(torch.linalg.vector_norm(ap-ex)/torch.linalg.vector_norm(ex)); log['ic_evals'] = nev
        log['ic_err_pert'] = float(torch.linalg.vector_norm(ap-ex)/torch.linalg.vector_norm(ex - feq(phys(ic))))
        print(f'initial condition: {nev} evaluations = {nev/float(N)**D:.2e} of the grid, bonds {tt_bonds(cores)}, error {log["ic_err"]:.2e} (of the perturbation {log["ic_err_pert"]:.2e}), {time.time()-t0:.0f}s', flush=True)
    HH = []
    for n in range(a.steps+1):
        # ---- diagnostics at t_n, density modes after the half drift, field
        if a.state == 'dense':
            rho0 = dense_modes(f, 0.0); rho_h = dense_modes(f, 0.5*dt); rec = dense_diag(f)
        else:
            p0, g0 = phases(0.0); ph, gh = phases(0.5*dt); both = tt_modes(cg, lay, torch.cat([p0, ph])); rho0 = both[:len(p0)]*g0; rho_h = both[len(p0):]*gh
            rec = tt_diag(cores); rec.update(chi=max(tt_bonds(cores)), bonds=tt_bonds(cores), params=tt_params(cores))
        _, ee = field(rho0); Eg, ee_h = field(rho_h); r0c = rho0[itrack].cpu().numpy()
        rec.update(step=n, t=n*dt, ee=ee, ee_half=ee_h, etot=rec['ke'] + ee, modes=[[float(z.real), float(z.imag)] for z in r0c])
        if n == 0: log['mass0'] = rec['mass']
        if n % a.save_every == 0 or n == a.steps:
            np.save(f'{R}/slices/{a.tag}_s{n}_rho.npy', rho0.cpu().numpy().astype(np.complex64))
            if a.state == 'dense':
                save_slices(n, lambda idx: f[tuple(idx.T)])
                if a.snap and n % a.save_every == 0: np.save(f'{R}/snap/{a.tag}_s{n}.npy', f.cpu().numpy().astype(np.float32))
            else:
                save_slices(n, lambda idx: evalpts(cg, idx)); np.savez(f'{R}/snap/{a.tag}_s{n}_tt.npz', *cores)
                if a.ref: compare(cg, n, rec)
        log['steps'].append(rec); log['wall'] = time.time() - t_start
        print(json.dumps({k_: (float(f'{v_:.6g}') if isinstance(v_, float) else v_) for k_, v_ in rec.items() if k_ not in ('bonds', 'modes', 'mom')}), flush=True)
        if n % 10 == 0 or n == a.steps: json.dump(log, open(out_json, 'w'))
        if a.hist:
            if n < a.steps: HH.append(rho_h.cpu())
            if HH and (n % a.save_every == 0 or n == a.steps): os.makedirs(f'{R}/hist', exist_ok=True); np.save(f'{R}/hist/{a.tag}_rhoh.npy', torch.stack(HH).numpy())
        if n == a.steps or not math.isfinite(ee) or ee > 1e12: break
        # ---- one step
        torch.cuda.synchronize(); t0 = time.time(); torch.cuda.reset_peak_memory_stats()
        if a.state == 'dense': f = dense_step(f, Eg)
        else:
            ce = cg if a.prec == 'f64' else [c.float() for c in cg]; rmax = max(max(tt_bonds(cores)), 8)
            ch = int(min(2**19, max(2048, a.mem*2**30/(3*(1.5**lay.g + 1)*rmax*(8 if a.prec == 'f64' else 4) + 24*lay.dl))))
            def fun(dg):
                res = []
                for b0 in range(0, dg.shape[0], ch):
                    X0, V = backmap(phys(lay.index(dg[b0:b0+ch])), Eg)
                    if a.interp == 'cubic': res.append(tt_interp_cubic(ce, X0, V)); continue
                    i0, w0, w1 = interp_data(X0, V)
                    res.append(tt_interp(ce, lay, i0, w0.to(edt), w1.to(edt)).double())
                return torch.cat(res)
            cores, J, nev = build(fun, [min(a.rank, b_ + a.grow) for b_ in tt_bonds(cores)], J, a.sweeps)
            if a.renorm: cores[0] = cores[0]*(log['mass0']/(tt_moments(cores, lay, d)[0]*cell/Lx**d))
            cg = to_gpu(cores); log.setdefault('evals', []).append(nev)
        torch.cuda.synchronize(); log.setdefault('sec', []).append(time.time()-t0); log.setdefault('peak_GB', []).append(torch.cuda.max_memory_allocated()/2**30)
        torch.cuda.empty_cache()        # hand cached blocks back: the GPU is shared and chunk sizes vary from call to call
    log['wall'] = time.time() - t_start; log['finished'] = bool(len(log['steps']) == a.steps+1); json.dump(log, open(out_json, 'w'))


if __name__ == '__main__':
    main()
