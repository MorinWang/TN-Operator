"""Quantics tensor trains (QTT) for fields on a periodic 2^L x 2^L grid.
Site k (k = 0 is the coarsest scale) carries the fused digit d_k = 2*x_k + y_k of the k-th most
significant bits of the two grid indices, so a core is (r_{k-1}, 4, r_k)."""
import numpy as np, torch

def digits_from_xy(ix, iy, L):
    sh = torch.arange(L-1, -1, -1, device=ix.device)
    return 2*((ix[:, None] >> sh) & 1) + ((iy[:, None] >> sh) & 1)

def xy_from_digits(dg):
    L = dg.shape[1]; sh = torch.arange(L-1, -1, -1, device=dg.device)
    return ((dg >> 1) << sh).sum(1), ((dg & 1) << sh).sum(1)

def sites_nd(f):
    """dense array (N,)*D, N = 2^L  ->  tensor (2^D,)*L with one fused digit per scale (dimension 0 is the top bit of a digit).
    Done in two halves when D*L exceeds the number of dimensions torch can permute."""
    D = f.dim(); L = int(round(np.log2(f.shape[0])))
    if D*L <= 24:
        return f.reshape([2]*(D*L)).permute([a*L + k for k in range(L) for a in range(D)]).reshape([2**D]*L)
    a = L//2; b = L - a
    t = f.reshape([q for _ in range(D) for q in (2**a, 2**b)]).permute([2*i for i in range(D)] + [2*i+1 for i in range(D)]).reshape([2**a]*D + [2**(b*D)])
    t = t.reshape([2]*(a*D) + [2**(b*D)]).permute([i*a + k for k in range(a) for i in range(D)] + [a*D]).reshape([2**(a*D)] + [2**b]*D)
    t = t.reshape([2**(a*D)] + [2]*(b*D)).permute([0] + [1 + i*b + k for k in range(b) for i in range(D)])
    return t.reshape([2**D]*L)

def dense_nd(t, D):
    """inverse of sites_nd"""
    L = t.dim()
    if D*L <= 24:
        return t.reshape([2]*(D*L)).permute([k*D + a for a in range(D) for k in range(L)]).reshape([2**L]*D)
    a = L//2; b = L - a
    t = t.reshape([2**(a*D)] + [2]*(b*D)).permute([0] + [1 + k*D + i for i in range(D) for k in range(b)]).reshape([2**(a*D)] + [2**b]*D)
    t = t.reshape([2]*(a*D) + [2**(b*D)]).permute([k*D + i for i in range(D) for k in range(a)] + [a*D]).reshape([2**a]*D + [2**b]*D)
    return t.permute([j for i in range(D) for j in (i, D+i)]).reshape([2**L]*D)

def to_sites(f): return sites_nd(f)
def from_sites(t): return dense_nd(t, 2)

def tt_svd_sites(t, eps=None, chi=None):
    """TT-SVD of a site tensor (d,)*L. Wide unfoldings are handled through the small Gram matrix in float64."""
    L = t.dim(); d = t.shape[0]; nrm = torch.linalg.vector_norm(t); delta = 0.0 if eps is None else eps*nrm/np.sqrt(L-1)
    cores, r, M, err2 = [], 1, t.reshape(d, -1), 0.0
    for k in range(L-1):
        M = M.reshape(r*d, -1)
        if M.shape[1] > 4*M.shape[0]:
            ev, U = torch.linalg.eigh(M.double() @ M.double().T); ev = ev.flip(0).clamp_min(0); U = U.flip(1); s = ev.sqrt()
            tail = torch.sqrt(torch.flip(torch.cumsum(torch.flip(s**2, [0]), 0), [0]))
            keep = len(s) if eps is None else max(1, int((tail > delta).sum()))
            if chi is not None: keep = min(keep, chi)
            keep = max(1, min(keep, int((s > 1e-7*s[0]).sum()))); U = U[:, :keep].to(M.dtype); err2 += float((s[keep:]**2).sum())
            cores.append(U.reshape(r, d, keep)); M = U.T @ M; r = keep
        else:
            U, s, Vh = torch.linalg.svd(M, full_matrices=False)
            tail = torch.sqrt(torch.flip(torch.cumsum(torch.flip(s**2, [0]), 0), [0]))
            keep = len(s) if eps is None else max(1, int((tail > delta).sum()))
            if chi is not None: keep = min(keep, chi)
            err2 += float((s[keep:]**2).sum()); cores.append(U[:, :keep].reshape(r, d, keep)); M = s[:keep, None]*Vh[:keep]; r = keep
    cores.append(M.reshape(r, d, 1))
    return cores, float(np.sqrt(err2)/nrm)

def tt_svd(f, eps=None, chi=None):
    """TT-SVD of a dense (N,N) field. eps: relative Frobenius tolerance (split over cuts); chi: bond cap.
    Returns (cores, relative error actually committed)."""
    return tt_svd_sites(sites_nd(f), eps, chi)

def tt_dense(cores):
    T = cores[0].reshape(4, -1)
    for c in cores[1:]: T = (T @ c.reshape(c.shape[0], -1)).reshape(-1, c.shape[2])
    return from_sites(T.reshape([4]*len(cores)))

def tt_params(cores): return sum(c.numel() for c in cores)
def tt_bonds(cores): return [c.shape[2] for c in cores[:-1]]

def site_apply(v, core, dcol):
    """v (M,r) times the matrix core[:, digit, :] chosen per row by dcol (M,): one matrix product per digit value,
    no per-point copies of the core."""
    out = torch.empty(v.shape[0], core.shape[2], dtype=v.dtype, device=v.device)
    for s_ in range(core.shape[1]):
        idx = (dcol == s_).nonzero(as_tuple=True)[0]
        if idx.numel(): out[idx] = v[idx] @ core[:, s_, :]
    return out

def tt_prefix(cores, dg, chunk=1 << 20):
    """left partial products at multi-indices dg (M, len(cores)) -> (M, r)"""
    out = []
    for b in range(0, dg.shape[0], chunk):
        d = dg[b:b+chunk]; v = cores[0][0, d[:, 0], :]
        for k in range(1, len(cores)): v = site_apply(v, cores[k], d[:, k])
        out.append(v)
    return torch.cat(out)

def tt_eval(cores, dg, chunk=1 << 20):
    """values at multi-indices dg (M,L)"""
    return tt_prefix(cores, dg, min(chunk, 1 << 20) if chunk else 1 << 20)[:, 0]

def tt_round(cores, chi, eps=None):
    """QR sweep to the right, truncated SVD sweep to the left. Keeps at most chi singular values per bond and,
    if eps is given, drops the tail below eps * norm / sqrt(L-1) (so bonds follow the numerical rank)."""
    cs = [c.clone() for c in cores]; L = len(cs)
    for k in range(L-1):
        r0, d, r1 = cs[k].shape; Q, Rm = torch.linalg.qr(cs[k].reshape(r0*d, r1))
        cs[k] = Q.reshape(r0, d, -1); cs[k+1] = torch.einsum('ab,bsc->asc', Rm, cs[k+1])
    delta = 0.0 if eps is None else eps*float(torch.linalg.vector_norm(cs[-1]))/np.sqrt(L-1)
    for k in range(L-1, 0, -1):
        r0, d, r1 = cs[k].shape; U, s, Vh = torch.linalg.svd(cs[k].reshape(r0, d*r1), full_matrices=False)
        tail = torch.sqrt(torch.flip(torch.cumsum(torch.flip(s**2, [0]), 0), [0]))
        keep = min(chi, len(s)) if eps is None else max(1, min(chi, int((tail > delta).sum())))
        cs[k] = Vh[:keep].reshape(keep, d, r1); cs[k-1] = torch.einsum('asb,bc->asc', cs[k-1], U[:, :keep]*s[:keep])
    return cs

def tt_low_modes(cores, Nc):
    """Fourier coefficients of the field for |kx|,|ky| < Nc/2 (torch.fft.fft2 convention, grid N),
    returned as an (Nc,Nc) array already rescaled to the Nc grid. Each plane wave is a product state."""
    L = len(cores); N = 2**L; dev = cores[0].device; cd = torch.complex128
    k = torch.fft.fftfreq(Nc, 1.0/Nc, device=dev).to(torch.float64); KX, KY = torch.meshgrid(k, k, indexing='ij')
    kx, ky = KX.reshape(-1), KY.reshape(-1); v = torch.ones(kx.numel(), 1, dtype=cd, device=dev)
    xb = torch.tensor([0, 0, 1, 1], device=dev, dtype=torch.float64); yb = torch.tensor([0, 1, 0, 1], device=dev, dtype=torch.float64)
    for j, c in enumerate(cores):
        ph = torch.exp(-1j*(2*np.pi/N)*2**(L-1-j)*(kx[:, None]*xb + ky[:, None]*yb))      # (M,4)
        v = torch.einsum('mr,rsq,ms->mq', v, c.to(cd), ph)
    out = v[:, 0].reshape(Nc, Nc)*(Nc/N)**2
    out[Nc//2, :] = 0; out[:, Nc//2] = 0
    return out

def tt_coarse(cores, m):
    """block means on the 2^m x 2^m grid (contract the fine sites with the uniform average)"""
    v = torch.ones(1, dtype=cores[0].dtype, device=cores[0].device)
    for c in reversed(cores[m:]): v = c.mean(1) @ v
    T = cores[0].reshape(4, -1)
    for c in cores[1:m]: T = (T @ c.reshape(c.shape[0], -1)).reshape(-1, c.shape[2])
    return from_sites((T @ v).reshape([4]*m))

def tt_window(cores, x0, y0, n):
    """dense n x n window with lower corner (x0,y0), periodic"""
    L = len(cores); N = 2**L; dev = cores[0].device
    ix = torch.remainder(x0 + torch.arange(n, device=dev), N); iy = torch.remainder(y0 + torch.arange(n, device=dev), N)
    IX, IY = torch.meshgrid(ix, iy, indexing='ij')
    return tt_eval(cores, digits_from_xy(IX.reshape(-1), IY.reshape(-1), L), chunk=max(2048, int(1.5e8/max(c.shape[2] for c in cores)**2))).reshape(n, n)

def pivot_rows(Q):
    """r rows of Q (n x r) chosen greedily by largest residual norm (column-pivoted QR of Q^T)"""
    A = Q.T.copy(); r = A.shape[0]; piv = []; norms = (A*A).sum(0)
    for _ in range(r):
        j = int(np.argmax(norms)); piv.append(j); v = A[:, j]/np.sqrt(max(norms[j], 1e-300)); A = A - np.outer(v, v @ A)
        norms = (A*A).sum(0); norms[piv] = -1.0
    return np.array(piv)

def maxvol_rows(Q, iters=100, tol=1.02):
    n, r = Q.shape
    if n == r: return np.arange(r), Q @ np.linalg.inv(Q)
    p = pivot_rows(Q)
    B = np.linalg.solve(Q[p].T, Q.T).T
    for _ in range(iters):
        i, j = np.unravel_index(np.argmax(np.abs(B)), B.shape)
        if abs(B[i, j]) <= tol: break
        row = B[i].copy(); row[j] -= 1.0; B = B - np.outer(B[:, j], row)/B[i, j]; p[j] = i
    return p, B

def tt_cross(fun, L, ranks, J=None, sweeps=1, dev='cuda', seed=0, d=4, state=None):
    """Cross interpolation of fun(dg (M,L) long) -> (M,) with fixed bond ranks (list of L-1).
    J: optional list of right index sets (J[k] has shape (ranks[k], L-1-k)) to start from.
    Returns (cores, J, number of function evaluations)."""
    g = torch.Generator(device='cpu').manual_seed(seed); nev = 0
    r = [1] + [min(ranks[k], d**(k+1), d**(L-1-k)) for k in range(L-1)] + [1]
    if J is None: J = [torch.randint(0, d, (r[k+1], L-1-k), generator=g).to(dev) for k in range(L-1)]
    J = [j.to(dev) for j in J]
    for k in range(L-1):          # bring the starting index sets to the requested ranks
        if J[k].shape[0] > r[k+1]: J[k] = J[k][:r[k+1]]
        elif J[k].shape[0] < r[k+1]: J[k] = torch.cat([J[k], torch.randint(0, d, (r[k+1]-J[k].shape[0], L-1-k), generator=g).to(dev)])
    J = J + [torch.zeros(1, 0, dtype=torch.long, device=dev)]
    s = torch.arange(d, device=dev)
    def block(Ik, Jk):   # values on Ik x s x Jk -> (a, d, b)
        a, b = Ik.shape[0], Jk.shape[0]
        dg = torch.cat([Ik[:, None, None, :].expand(a, d, b, -1), s[None, :, None, None].expand(a, d, b, 1),
                        Jk[None, None, :, :].expand(a, d, b, -1)], -1).reshape(a*d*b, L)
        return fun(dg).reshape(a, d, b)
    def left_sweep(build):
        nonlocal nev
        I = [torch.zeros(1, 0, dtype=torch.long, device=dev)]; cores = []
        for k in range(L-1):
            C = block(I[k], J[k]); nev += C.numel(); a, _, b = C.shape
            Q, _ = np.linalg.qr(C.reshape(a*d, b).double().cpu().numpy()); p, Bm = maxvol_rows(Q)
            p = torch.tensor(p, device=dev)
            I.append(torch.cat([I[k][p // d], (p % d)[:, None]], 1))
            if build: cores.append(torch.tensor(Bm, device=dev).reshape(a, d, -1))
        if build:
            C = block(I[L-1], J[L-1]); nev += C.numel(); cores.append(C.double())
        return I, cores
    for sw in range(sweeps):
        if sw == 0 and state is not None and 'I' in state: I = state['I']      # row sets of the previous call: saves one half sweep
        else: I, _ = left_sweep(False)
        for k in range(L-2, -1, -1):      # update J[k] from I[k+1], J[k+1]
            C = block(I[k+1], J[k+1]); nev += C.numel(); a, _, b = C.shape
            Q, _ = np.linalg.qr(C.reshape(a, d*b).double().cpu().numpy().T); p, _ = maxvol_rows(Q)
            p = torch.tensor(p, device=dev)
            J[k] = torch.cat([(p // b)[:, None], J[k+1][p % b]], 1)
    I, cores = left_sweep(True)
    if state is not None: state['I'] = I
    return cores, J[:-1], nev


def rect_rows(Q, m):
    """m >= r rows of Q (n x r): r rows by maximum volume, then rows added greedily where the interpolation
    coefficients are largest (rectangular maximum volume). Returns sorted-by-selection row indices."""
    n, r = Q.shape
    if m >= n: return np.arange(n)
    p, B = maxvol_rows(Q); p = list(p); chosen = np.zeros(n, bool); chosen[p] = True
    C = B.copy(); l = (C*C).sum(1)
    for _ in range(max(0, m - r)):
        l[chosen] = -1.0; i = int(l.argmax())
        if l[i] <= 1e-14: break
        c = C[i].copy(); den = 1.0 + c @ c; Cc = C @ c
        C = np.concatenate([C - np.outer(Cc, c)/den, (Cc/den)[:, None]], 1); l = l - Cc*Cc/den; p.append(i); chosen[i] = True
    return np.array(p)


# ---- the same row-selection routines on the GPU (float64); used by the cross interpolation
def pivot_rows_t(Q):
    """r starting rows of Q (n x r) from the pivots of an LU factorization (one GPU call)"""
    n, r = Q.shape; piv = torch.linalg.lu_factor(Q)[1].cpu().numpy() - 1; perm = np.arange(n)
    for i, p in enumerate(piv): perm[i], perm[p] = perm[p], perm[i]
    return torch.tensor(perm[:r].copy(), device=Q.device)

def maxvol_rows_t(Q, iters=100, tol=1.02):
    n, r = Q.shape
    if n == r: return torch.arange(r, device=Q.device), Q @ torch.linalg.inv(Q)
    p = pivot_rows_t(Q); B = torch.linalg.solve(Q[p].T, Q.T).T
    for _ in range(iters):
        idx = int(torch.argmax(B.abs())); i, j = idx // r, idx % r
        if abs(float(B[i, j])) <= tol: break
        row = B[i].clone(); row[j] -= 1.0; B = B - torch.outer(B[:, j], row)/B[i, j]; p[j] = i
    return p, B

def rect_rows_t(Q, m, rounds=4):
    """m >= r rows of Q (n x r): maximum-volume rows, then in a few rounds the rows whose least-squares
    coefficients on the current set are largest."""
    n, r = Q.shape
    if m >= n: return torch.arange(n, device=Q.device)
    p, B = maxvol_rows_t(Q); chosen = torch.zeros(n, dtype=torch.bool, device=Q.device); chosen[p] = True; left = m - r
    for rd in range(rounds):
        if left <= 0: break
        k = int(np.ceil(left/(rounds - rd))); l = (B*B).sum(1); l[chosen] = -1.0; add = torch.topk(l, k).indices
        p = torch.cat([p, add]); chosen[add] = True; left -= k
        if left > 0:
            Qs = Q[p]; B = Q @ torch.linalg.solve(Qs.T @ Qs, Qs.T)           # coefficients on the enlarged set
    return p


def tt_cross_os(fun, L, ranks, J=None, sweeps=1, dev='cuda', seed=0, d=4, over=2.0, rcond=1e-6, record=None):
    """Cross interpolation with oversampled rows and least-squares cores.
    Columns: index sets J_k of size r_k, refreshed by one maximum-volume sweep as in tt_cross.
    Rows: nested sets I_k of size m_k ~ over * r_k (rectangular maximum volume).
    Cores: G_k = C_k P_k^+ with C_k = f(I_{k-1} x s x J_k), P_k = f(I_k x J_k) and a truncated pseudo-inverse,
    i.e. the minimum-norm weights that reproduce the sampled columns. Bonds of the result are m_k; round afterwards.
    Returns (cores, J, evaluations)."""
    g = torch.Generator(device='cpu').manual_seed(seed); nev = 0
    r = [1] + [min(ranks[k], d**(k+1), d**(L-1-k)) for k in range(L-1)] + [1]
    if J is None: J = [torch.randint(0, d, (r[k+1], L-1-k), generator=g).to(dev) for k in range(L-1)]
    J = [j.to(dev) for j in J]
    for k in range(L-1):
        if J[k].shape[0] > r[k+1]: J[k] = J[k][:r[k+1]]
        elif J[k].shape[0] < r[k+1]: J[k] = torch.cat([J[k], torch.randint(0, d, (r[k+1]-J[k].shape[0], L-1-k), generator=g).to(dev)])
    J = J + [torch.zeros(1, 0, dtype=torch.long, device=dev)]; s = torch.arange(d, device=dev)
    def block(Ik, Jk):
        nonlocal nev
        a, b = Ik.shape[0], Jk.shape[0]
        dg = torch.cat([Ik[:, None, None, :].expand(a, d, b, -1), s[None, :, None, None].expand(a, d, b, 1), Jk[None, None, :, :].expand(a, d, b, -1)], -1).reshape(a*d*b, L)
        nev += a*d*b
        if record is not None: record.append(dg.cpu())
        return fun(dg).reshape(a, d, b)
    def rows_of(Ik, p):
        return torch.cat([Ik[p // d], (p % d)[:, None]], 1)
    for _ in range(sweeps):
        I = [torch.zeros(1, 0, dtype=torch.long, device=dev)]
        for k in range(L-1):                                   # square row sets, only to refresh the columns
            C = block(I[k], J[k]); a, _, b = C.shape; Q, _ = torch.linalg.qr(C.reshape(a*d, b).double()); p, _ = maxvol_rows_t(Q); I.append(rows_of(I[k], p))
        for k in range(L-2, -1, -1):
            C = block(I[k+1], J[k+1]); a, _, b = C.shape; Q, _ = torch.linalg.qr(C.reshape(a, d*b).double().T); p, _ = maxvol_rows_t(Q)
            J[k] = torch.cat([(p // b)[:, None], J[k+1][p % b]], 1)
    I = [torch.zeros(1, 0, dtype=torch.long, device=dev)]; cores = []
    for k in range(L-1):                                       # build with oversampled rows
        C = block(I[k], J[k]); a, _, b = C.shape; Cm = C.reshape(a*d, b).double()
        Q, _ = torch.linalg.qr(Cm); m = min(a*d, max(b, int(round(over*b)))); pt = rect_rows_t(Q, m)
        Pm = Cm[pt]; ev, Vv = torch.linalg.eigh(Pm.T @ Pm); keep = ev > (rcond**2)*ev[-1]        # truncated pseudo-inverse through the small Gram matrix
        G = ((Cm @ Vv[:, keep])/ev[keep]) @ (Vv[:, keep].T @ Pm.T)
        cores.append(G.reshape(a, d, len(pt))); I.append(rows_of(I[k], pt))
    cores.append(block(I[L-1], J[L-1]).double())
    return cores, J[:-1], nev
