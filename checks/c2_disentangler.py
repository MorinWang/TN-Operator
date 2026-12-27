"""C2 (GPU): FAMPS-style disentangler on QTT. One orthogonal gate G (16x16) on the two fused sites
straddling the worst cut, fitted by alternating truncated SVD / Procrustes (Evenbly-Vidal) to
minimise the rank-chi truncation error of that cut. Shared gate (fit on 6 snapshots, test on 6)
and per-sample gate. Decaying NS nu=2e-4 at N=256 and N=1024. All linear algebra on cuda."""
import numpy as np, torch
from qtt_tools import ns_decay, to_qtt, tt_bonds, dev
def cut4(f, c, L):
    t = torch.tensor(to_qtt(f/np.linalg.norm(f)).copy(), dtype=torch.float64, device=dev)
    return t.reshape(4**(c-1), 16, 4**(L-c-1))
def apply(G, T3):
    a, _, d = T3.shape; return torch.einsum('pq,aqd->apd', G, T3).reshape(a*4, 4*d)
def terr(T3, G, chi):
    s = torch.linalg.svdvals(apply(G, T3)); return float(torch.sqrt((s[chi:]**2).sum()))
def fit(Ts, chi, iters=60):
    G = torch.eye(16, dtype=torch.float64, device=dev)
    for _ in range(iters):
        E = torch.zeros(16, 16, dtype=torch.float64, device=dev)
        for T3 in Ts:
            a, _, d = T3.shape; U, s, Vt = torch.linalg.svd(apply(G, T3), full_matrices=False)
            Pk = (U[:, :chi]*s[:chi]) @ Vt[:chi]; E += torch.einsum('apd,aqd->pq', Pk.reshape(a, 16, d), T3)
        U, _, Vt = torch.linalg.svd(E); G = U @ Vt
    return G
for N in (256, 1024):
    L = int(np.log2(N)); fields = [ns_decay(N, s, T=2.0, nu=2e-4, kpeak=6.0) for s in range(10, 22)]
    b0 = tt_bonds(to_qtt(fields[0]), 1e-2); c = int(np.argmax(b0))+1
    print(f"N={N}: sample-0 bonds at 1e-2: {b0} | gate on fused sites {c},{c+1}", flush=True)
    tr, te = [cut4(f, c, L) for f in fields[:6]], [cut4(f, c, L) for f in fields[6:]]
    I = torch.eye(16, dtype=torch.float64, device=dev)
    for chi in (16, 32, 64):
        G = fit(tr, chi)
        ei = np.mean([terr(T, I, chi) for T in te]); es = np.mean([terr(T, G, chi) for T in te])
        ep = np.mean([terr(T, fit([T], chi, 40), chi) for T in te[:3]]); ei3 = np.mean([terr(T, I, chi) for T in te[:3]])
        print(f"  chi={chi:3d} rel. trunc. error: identity {ei:.4f} | shared gate {es:.4f} | per-sample {ep:.4f} (identity same 3: {ei3:.4f})", flush=True)
