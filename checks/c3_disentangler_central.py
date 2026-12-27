"""C3 (GPU, batched): which disentangler, if any, lowers the QTT rank of 2D turbulence at the
central scale cut (after fused site c=4)? Gate acts on fused sites (c, c+1) (16x16), straddling
the cut. Variants (fitted per sample by alternating truncated SVD / environment update):
  orth      : one orthogonal gate (Procrustes)
  perm      : one permutation gate (linear assignment; commutes with pointwise nonlinearities)
  ctrl-m    : a different orthogonal gate for each coarse block at depth m (4^m gates; m=c-1 = every
              block has its own gate: the spatially local FAMPS analogue)
  perm-ctrl : permutation gates, one per coarse block (m=c-1)
plus a shared orth gate (fit on 6 snapshots, test on 6) as the static baseline.
Decaying NS nu=2e-4, N=256 and N=1024; all samples batched into single GPU calls; float32
(A16 fp64 SVD is ~8x slower; truncation errors ~1e-2..1e-3 are far above fp32 precision)."""
import os, numpy as np, torch
from scipy.optimize import linear_sum_assignment
torch.set_num_threads(1)
from qtt_tools import ns_decay, to_qtt, tt_bonds, dev
c = 4
def tens(fs, L):  # batch (B, prefix, 16, rest)
    return torch.stack([torch.tensor(to_qtt(f/np.linalg.norm(f)).copy(), dtype=torch.float32, device=dev)
                        .reshape(4**(c-1), 16, 4**(L-c-1)) for f in fs])
def apply(G, T, m):  # G (B or 1, 4^m, 16, 16); T (B, P, 16, R)
    B, P, _, R = T.shape; T5 = T.reshape(B, 4**m, P//4**m, 16, R)
    return torch.einsum('bapq,baoqr->baopr', G.expand(B, -1, -1, -1), T5).reshape(B, P*4, 4*R)
def errs(G, T, m, chi):
    s = torch.linalg.svdvals(apply(G, T, m)); return torch.sqrt((s[:, chi:]**2).sum(1)).cpu().numpy()
def fit(T, chi, m=0, perm=False, shared=False, iters=40):
    B, P, _, R = T.shape; nG = 1 if shared else B
    G = torch.eye(16, dtype=torch.float32, device=dev).repeat(nG, 4**m, 1, 1)
    T5 = T.reshape(B, 4**m, P//4**m, 16, R)
    for _ in range(iters):
        U, s, Vt = torch.linalg.svd(apply(G, T, m), full_matrices=False)
        Pk = ((U[:, :, :chi]*s[:, None, :chi]) @ Vt[:, :chi]).reshape(B, 4**m, P//4**m, 16, R)
        E = torch.einsum('baopr,baoqr->bapq', Pk, T5)
        if shared: E = E.sum(0, keepdim=True)
        if perm:
            En = E.cpu().numpy(); G = torch.zeros_like(G)
            for b in range(nG):
                for a in range(4**m):
                    r, ci = linear_sum_assignment(-En[b, a]); G[b, a, r, ci] = 1.0
        else:
            U2, _, V2 = torch.linalg.svd(E); G = U2 @ V2
    return G
if __name__ == '__main__':
    for N in (256, 1024):
        L = int(np.log2(N)); cache = f'../results/ns_nu2e-4_N{N}.npy'
        if os.path.exists(cache): fields = list(np.load(cache))
        else:
            fields = [ns_decay(N, s, T=2.0, nu=2e-4, kpeak=6.0) for s in range(10, 22)]; np.save(cache, np.stack(fields))
        print(f"N={N}: bonds of sample 0 at 1e-2 {tt_bonds(to_qtt(fields[0]), 1e-2)}; cut after fused site {c}", flush=True)
        tr, te = tens(fields[:6], L), tens(fields[6:], L)
        I = torch.eye(16, dtype=torch.float32, device=dev)[None, None]
        for chi in (16, 32, 48):
            row = {'identity': errs(I, te, 0, chi).mean(), 'shared orth': errs(fit(tr, chi, shared=True), te, 0, chi).mean()}
            for name, m, perm in (('orth', 0, False), ('perm', 0, True), ('ctrl-1', 1, False), ('ctrl-2', 2, False),
                                  (f'ctrl-{c-1}', c-1, False), (f'perm-ctrl-{c-1}', c-1, True)):
                row[name] = errs(fit(te, chi, m, perm), te, m, chi).mean()
            print(f"  chi={chi:3d} rel. trunc. error " + " | ".join(f"{k} {v:.4f}" for k, v in row.items()), flush=True)
