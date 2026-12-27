"""C4 (GPU, float32): is the per-block disentangler gain real at equal cost?
(a) Whole-QTT error vs total parameters: rank-capped TT-SVD (cap chi at every cut) of f (identity)
    versus of D f with a block-controlled orthogonal gate field D (one 16x16 gate per coarse block at
    depth m=3, on fused sites 4,5, fitted for the central cut at that chi). Params = TT cores (+ gate dof
    64*120 for D). Error is exact because D is orthogonal: ||D^T TT(Df) - f|| = ||TT(Df) - Df||.
(b) Is the fitted gate field compressible? singular values of the (64 blocks x 256) gate matrix and its
    QTT bonds over the 3 coarse fused sites -> MPO cost of D.
(c) Permutation gates (the only gates that commute with Hadamard products; signs are NOT allowed:
    (s a)*(s b) = a*b != s(a*b)) initialised by rounding the orthogonal solution, then refined.
Data: cached decaying NS, nu=2e-4, N=256 (12 snapshots, test on the last 6)."""
import numpy as np, torch
from scipy.optimize import linear_sum_assignment
torch.set_num_threads(1)
from qtt_tools import to_qtt, dev
from c3_disentangler_central import fit, apply, errs
L, c, m = 8, 4, 3
F = np.load('../results/ns_nu2e-4_N256.npy')[6:]
T = torch.stack([torch.tensor(to_qtt(f/np.linalg.norm(f)).copy(), dtype=torch.float32, device=dev) for f in F])  # (B,4,...,4)
B = T.shape[0]
def tt_capped(X, chi):  # X (B, 4,...,4) -> (rel err per sample, params per sample) with bond cap chi
    errs2 = torch.zeros(B, device=dev); params = 0; Mx = X.reshape(B, 4, -1); r = 1
    for i in range(L-1):
        Mx = Mx.reshape(B, r*4, -1); U, s, Vt = torch.linalg.svd(Mx, full_matrices=False)
        k = min(chi, s.shape[1]); errs2 += (s[:, k:]**2).sum(1); params += r*4*k; r = k; Mx = s[:, :k, None]*Vt[:, :k]
    params += r*4
    return torch.sqrt(errs2).cpu().numpy(), params
def as_cut(X):
    return X.reshape(B, 4**(c-1), 16, 4**(L-c-1))
print("(a) whole-QTT relative error vs total parameters (mean over 6 test snapshots)")
for chi in (8, 12, 16, 24, 32, 48, 64):
    e_id, p_id = tt_capped(T, chi)
    G = fit(as_cut(T), chi, m=m)                                   # (B, 64, 16, 16)
    DT = apply(G, as_cut(T), m).reshape(T.shape)
    e_d, p_d = tt_capped(DT, chi)
    print(f"  chi={chi:3d}  identity err {e_id.mean():.4f} params {p_id:6d} | ctrl-{m} err {e_d.mean():.4f} params {p_d:6d}+{64*120} gates = {p_d+64*120:6d}", flush=True)
    if chi == 16: G16 = G
print("(b) compressibility of the fitted gate field at chi=16 (sample 0)")
Gm = (G16[0] - torch.eye(16, device=dev)).reshape(64, 256)
s = torch.linalg.svdvals(Gm).cpu().numpy(); s = s/s[0]
print("  normalised singular values of (G_b - I) over blocks:", np.round(s[:12], 3), " rank@1e-1:", int((s > 1e-1).sum()), " rank@1e-2:", int((s > 1e-2).sum()))
print("(c) permutation gates initialised by rounding the orthogonal solution")
def perm_from(G):
    P = torch.zeros_like(G); Gn = G.cpu().numpy()
    for b in range(G.shape[0]):
        for a in range(G.shape[1]):
            r, ci = linear_sum_assignment(-Gn[b, a]); P[b, a, r, ci] = 1.0
    return P
for chi in (16, 32):
    X = as_cut(T); Go = fit(X, chi, m=m); P0 = perm_from(Go)
    # refine: alternate truncated SVD / assignment, starting from P0
    Pk = P0.clone()
    for _ in range(30):
        Bb, Pp, _, R = X.shape; X5 = X.reshape(Bb, 4**m, Pp//4**m, 16, R)
        U, sv, Vt = torch.linalg.svd(apply(Pk, X, m), full_matrices=False)
        Prj = ((U[:, :, :chi]*sv[:, None, :chi]) @ Vt[:, :chi]).reshape(Bb, 4**m, Pp//4**m, 16, R)
        Pk = perm_from(torch.einsum('baopr,baoqr->bapq', Prj, X5))
    I = torch.eye(16, device=dev)[None, None]
    print(f"  chi={chi:3d} cut error: identity {errs(I, X, 0, chi).mean():.4f} | orth ctrl-{m} {errs(Go, X, m, chi).mean():.4f} | rounded perm {errs(P0, X, m, chi).mean():.4f} | refined perm {errs(Pk, X, m, chi).mean():.4f}", flush=True)
