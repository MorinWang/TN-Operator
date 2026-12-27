"""A solver of the size of the data grid for the ocean task: a 1.5-layer quasi-geostrophic forecast of the
surface currents from the altimetry alone, the model behind dynamical interpolation of sea level (Ubelmann et al. 2015).
Day t0: the stream function psi on all cells is fitted to the observed geostrophic currents by least squares (centred
differences, a small gradient penalty that also fills the land). Potential vorticity q = lap(psi) - psi/Ld^2 + f is carried by
the flow, dq/dt = -J(psi, q) + nu lap(zeta), with the Arakawa Jacobian on the longitude-latitude grid, RK4 and 2-hour steps,
and inverted on the interior ocean cells with psi held at its day-t0 values on land and on the edge of the box (open boundaries
frozen). The forecast currents are the observed currents of day t0 plus the change of the QG currents since t0, so day 0 equals
the frozen forecast and the QG model only supplies the evolution. Ld and nu are chosen on the validation year (2023) by the
7-day backward-map error over the interior of the box.
usage: python ocean_qg.py fit           (scan; writes results/ocean/qg_fit.json, then ocean_eval.py includes method 'qg')"""
import json, math, os, sys, time, numpy as np, torch, scipy.sparse as sp, scipy.sparse.linalg as spl
from ocean_data import H, W, LAT0, DEG, DR, R_EARTH, OMEGA, TMAX

dev = 'cuda'; R = os.environ.get('OCEAN_RESULTS', '/root/tnop/results/ocean')
LAT = LAT0 + DEG*np.arange(H); PHI = np.radians(LAT); CPHI = np.cos(PHI)
CP = np.cos(np.radians(LAT + DEG/2)); CM = np.cos(np.radians(LAT - DEG/2)); FCOR = 2*OMEGA*np.sin(PHI)
STEPS_PER_DAY = 12; DT = 86400.0/STEPS_PER_DAY
def _fit_params():
    f = f'{R}/qg_fit.json'
    return json.load(open(f))['best'] if os.path.exists(f) else dict(Ld_km=30.0, nu=0.0)

class Region:
    """operators of one box (one land mask)"""
    def __init__(s, mask, Ld_km):
        s.mask = mask.astype(bool); s.Ld = Ld_km*1e3; n = H*W; idx = np.arange(n).reshape(H, W)
        s.edge = np.zeros((H, W), bool); s.edge[0] = s.edge[-1] = True; s.edge[:, 0] = s.edge[:, -1] = True
        s.inner = s.mask & ~s.edge; s.ii = idx[s.inner]; s.nint = len(s.ii)
        # least-squares fit of psi to (u, v): u = -(psi_{j+1} - psi_{j-1})/(2 R dphi), v = (psi_{i+1} - psi_{i-1})/(2 R cos(phi) dlam)
        rows, cols, vals, r = [], [], [], 0
        jj, ii = np.where(s.mask)
        for j, i in zip(jj, ii):
            jn, js = min(j+1, H-1), max(j-1, 0); c = -1.0/((jn - js)*R_EARTH*DR)
            rows += [r, r]; cols += [idx[jn, i], idx[js, i]]; vals += [c, -c]; r += 1
        for j, i in zip(jj, ii):
            ie, iw = min(i+1, W-1), max(i-1, 0); c = 1.0/((ie - iw)*R_EARTH*CPHI[j]*DR)
            rows += [r, r]; cols += [idx[j, ie], idx[j, iw]]; vals += [c, -c]; r += 1
        s.A = sp.csr_matrix((vals, (rows, cols)), shape=(r, n)); s.nu_rows = len(jj)
        gx = sp.diags([-np.ones(n), np.ones(n-1)], [0, 1], shape=(n, n)).tolil(); gx[np.arange(W-1, n, W), :] = 0      # forward differences along a row
        gy = sp.diags([-np.ones(n), np.ones(n-W)], [0, W], shape=(n, n)).tolil(); gy[n-W:, :] = 0
        sc = 1.0/(R_EARTH*DR); P = (gx.tocsr()*sc).T @ (gx.tocsr()*sc) + (gy.tocsr()*sc).T @ (gy.tocsr()*sc)
        G = (s.A.T @ s.A + 1e-3*P).tocsc(); G = G + sp.identity(n)*1e-6*G.diagonal().mean(); s.lu = spl.splu(G.tocsc())
        # interior operator lap - 1/Ld^2, dense inverse on the GPU
        L = s._lap_matrix(); Li = L[s.ii][:, s.ii].toarray() - np.eye(s.nint)/s.Ld**2
        s.Minv = torch.linalg.inv(torch.tensor(Li, device=dev, dtype=torch.float32)); s.L = L      # well conditioned: eigenvalues between 1/Ld^2 and 8/dx^2
        s.f = torch.tensor(np.broadcast_to(FCOR[:, None], (H, W)).copy(), device=dev, dtype=torch.float32)
        s.cphi = torch.tensor(CPHI[:, None], device=dev, dtype=torch.float32); s.inner_t = torch.tensor(s.inner, device=dev); s.ii_t = torch.tensor(s.ii, device=dev)
        s.Lt = torch.sparse_csr_tensor(torch.tensor(L.indptr), torch.tensor(L.indices), torch.tensor(L.data, dtype=torch.float32), size=L.shape).to(dev)
        s.Au = s._t(s.A[:s.nu_rows]); s.Av = s._t(s.A[s.nu_rows:]); s.jj, s.iw = torch.tensor(jj, device=dev), torch.tensor(ii, device=dev)
    def _t(s, M): M = M.tocsr(); return torch.sparse_csr_tensor(torch.tensor(M.indptr), torch.tensor(M.indices), torch.tensor(M.data, dtype=torch.float32), size=M.shape).to(dev)
    def _lap_matrix(s):
        """five-point Laplacian on the sphere for every cell; at the edge of the box the outside neighbour is the cell itself"""
        n = H*W; rows, cols, vals = [], [], []; idx = np.arange(n).reshape(H, W); dy2 = (R_EARTH*DR)**2
        for j in range(H):
            dx2 = (R_EARTH*CPHI[j]*DR)**2; cn = CP[j]/(CPHI[j]*dy2); cs = CM[j]/(CPHI[j]*dy2)
            for i in range(W):
                k = idx[j, i]; nb = [(idx[j, min(i+1, W-1)], 1/dx2), (idx[j, max(i-1, 0)], 1/dx2), (idx[min(j+1, H-1), i], cn), (idx[max(j-1, 0), i], cs)]
                for c, w in nb: rows.append(k); cols.append(c); vals.append(w)
                rows.append(k); cols.append(k); vals.append(-(2/dx2 + cn + cs))
        return sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    def fit_psi(s, uv):
        """uv (B,2,H,W) numpy -> psi (B,H,W) numpy"""
        out = []
        for b in range(uv.shape[0]):
            rhs = np.concatenate([uv[b, 0][s.mask], uv[b, 1][s.mask]]); out.append(s.lu.solve(s.A.T @ rhs).reshape(H, W))
        return np.stack(out)
    def lap(s, psi):   # (B,H,W) -> (B,H,W)
        B = psi.shape[0]; return (s.Lt @ psi.reshape(B, -1).T).T.reshape(B, H, W)
    def uv(s, psi):    # currents of psi on the ocean cells, (B,2,H,W), zero on land
        B = psi.shape[0]; p = psi.reshape(B, -1).T; o = torch.zeros(B, 2, H, W, device=dev)
        o[:, 0, s.jj, s.iw] = (s.Au @ p).T; o[:, 1, s.jj, s.iw] = (s.Av @ p).T; return o
    def jac(s, psi, q):
        """Arakawa (1966) Jacobian J(psi, q) with x = longitude index (dim -1), y = latitude index (dim -2), per radian^2"""
        P = torch.nn.functional.pad(psi[:, None], (1, 1, 1, 1), mode='replicate')[:, 0]; Q = torch.nn.functional.pad(q[:, None], (1, 1, 1, 1), mode='replicate')[:, 0]
        c = lambda A, dy, dx: A[:, 1+dy:H+1+dy, 1+dx:W+1+dx]
        jpp = (c(P, 0, 1) - c(P, 0, -1))*(c(Q, 1, 0) - c(Q, -1, 0)) - (c(P, 1, 0) - c(P, -1, 0))*(c(Q, 0, 1) - c(Q, 0, -1))
        jpx = c(P, 0, 1)*(c(Q, 1, 1) - c(Q, -1, 1)) - c(P, 0, -1)*(c(Q, 1, -1) - c(Q, -1, -1)) - c(P, 1, 0)*(c(Q, 1, 1) - c(Q, 1, -1)) + c(P, -1, 0)*(c(Q, -1, 1) - c(Q, -1, -1))
        jxp = c(Q, 1, 0)*(c(P, 1, 1) - c(P, 1, -1)) - c(Q, -1, 0)*(c(P, -1, 1) - c(P, -1, -1)) - c(Q, 0, 1)*(c(P, 1, 1) - c(P, -1, 1)) + c(Q, 0, -1)*(c(P, 1, -1) - c(P, -1, -1))
        return (jpp + jpx + jxp)/(12.0*DR*DR)
    def forecast(s, uv0, nu=0.0):
        """uv0 (B,2,H,W) torch -> daily currents (B,TMAX+1,2,H,W)"""
        B = uv0.shape[0]; psi0 = torch.tensor(s.fit_psi(uv0.detach().cpu().double().numpy()), device=dev, dtype=torch.float32)
        res = uv0 - s.uv(psi0); bnd = psi0.clone(); bnd.reshape(B, -1)[:, s.ii_t] = 0; cb = s.lap(bnd).reshape(B, -1)[:, s.ii_t]
        q = s.lap(psi0) - psi0/s.Ld**2 + s.f; out = [uv0]
        def invert(q):
            p = psi0.clone(); p.reshape(B, -1)[:, s.ii_t] = (s.Minv @ (q.reshape(B, -1)[:, s.ii_t] - s.f.reshape(-1)[s.ii_t] - cb).T).T; return p
        def tend(q):
            p = invert(q); t = -s.jac(p, q)/(R_EARTH**2*s.cphi)
            if nu: t = t + nu*s.lap(s.lap(p))
            return t*s.inner_t
        for day in range(1, TMAX+1):
            for _ in range(STEPS_PER_DAY):
                k1 = tend(q); k2 = tend(q + 0.5*DT*k1); k3 = tend(q + 0.5*DT*k2); k4 = tend(q + DT*k3); q = q + DT/6*(k1 + 2*k2 + 2*k3 + k4)
            u = s.uv(invert(q)) + res; out.append(u*torch.tensor(s.mask, device=dev))
        return torch.stack(out, 1)

_CACHE = {}
def qg_seq(b, Ld_km=None, nu=None):
    """daily current sequences (B,TMAX+1,2,H,W) for a batch of Ocean.batch (uses b['x'][:, -1, 1:3] and the land mask)"""
    if Ld_km is None: q_ = _fit_params(); Ld_km, nu = q_['Ld_km'], q_['nu']
    uv0 = b['x'][:, -1, 1:3].float(); m = b['mask'][:, 0].bool().cpu().numpy(); out = torch.empty(uv0.shape[0], TMAX+1, 2, H, W, device=uv0.device)
    keys = [m[i].tobytes() for i in range(len(m))]
    for key in set(keys):
        sel = [i for i, k in enumerate(keys) if k == key]; ck = (key, Ld_km)
        if ck not in _CACHE:
            if len(_CACHE) > 3: _CACHE.clear()
            _CACHE[ck] = Region(m[sel[0]], Ld_km)
        for c0 in range(0, len(sel), 32): ss = sel[c0:c0+32]; out[ss] = _CACHE[ck].forecast(uv0[ss], nu)
    return out

if __name__ == '__main__' and sys.argv[1:2] == ['fit']:
    # python ocean_qg.py fit [Ld:nu ...]   default grid below; results are merged with an existing qg_fit.json
    from ocean_data import Ocean, EVAL_BOX, grid
    from ocean_models import seq_maps, baseline_seq
    ds = Ocean(); idx = ds.index('val', hist=3, clean=True, stride=6); r0, r1, c0, c1 = EVAL_BOX
    box = torch.zeros(H, W, dtype=torch.bool, device=dev); box[r0:r1, c0:c1] = True
    combos = [tuple(float(x) for x in c.split(':')) for c in sys.argv[2:]] or [(L, n) for L in (8.0, 15.0, 25.0, 40.0, 70.0, 150.0) for n in (0.0, 300.0)]
    old = json.load(open(f'{R}/qg_fit.json')) if os.path.exists(f'{R}/qg_fit.json') else dict(scan=[])
    res = [r for r in old['scan'] if 'Ld_km' in r and (r['Ld_km'], r['nu']) not in combos]; print(f'{len(idx)} validation forecasts', flush=True)
    def score(fn):
        errs = []
        for k in range(0, len(idx), 32):
            b = ds.batch(idx[k:k+32], 3, dev); X = seq_maps(fn(b), grid(dev, len(idx[k:k+32])))[0][7]
            e = (X - b['lab'][:, 0, 1]).norm(dim=-1); okb = b['ok'][:, 0, 1] & box.reshape(1, -1); errs.append(float((e*okb).sum()/okb.sum()))
        return float(np.mean(errs))
    if 'frozen_bwd7_cells' not in old:
        old['frozen_bwd7_cells'] = score(lambda b: baseline_seq('frozen', b['x'][:, -1, 1:3], b['clim'], b['rho']))
        old['damped_bwd7_cells'] = score(lambda b: baseline_seq('damped', b['x'][:, -1, 1:3], b['clim'], b['rho']))
    print('frozen', old['frozen_bwd7_cells'], 'damped', old['damped_bwd7_cells'], flush=True)
    for Ld, nu in combos:
        t0 = time.time(); rec = dict(Ld_km=Ld, nu=nu, bwd7_cells=score(lambda b: qg_seq(b, Ld, nu)), sec=time.time()-t0); res.append(rec); print(json.dumps(rec), flush=True)
    best = min(res, key=lambda r: r['bwd7_cells']); old.update(scan=res, best=dict(Ld_km=best['Ld_km'], nu=best['nu']))
    json.dump(old, open(f'{R}/qg_fit.json', 'w'), indent=1); print('best', best, flush=True)

if __name__ == '__main__' and sys.argv[1:2] == ['cache']:
    # python ocean_qg.py cache PART NPARTS : QG forecasts of the training days (index of ocean_train.py), part PART of NPARTS
    from ocean_data import Ocean
    k, n = int(sys.argv[2]), int(sys.argv[3]); ds = Ocean(labels=False); tr = ds.index('train', 3, use_dt=True, stride=2); mine = tr[k::n]
    out = f'/root/tnop/data/ocean/qg_cache'; os.makedirs(out, exist_ok=True); t0 = time.time()
    arr = np.lib.format.open_memmap(f'{out}/train_p{k}.npy', mode='w+', dtype=np.float16, shape=(len(mine), TMAX+1, 2, H, W))
    for i in range(0, len(mine), 32):
        b = ds.batch(mine[i:i+32], 3, dev, labels=False); arr[i:i+len(mine[i:i+32])] = qg_seq(b).cpu().numpy().astype(np.float16)
        if i % 320 == 0: print(f'{i}/{len(mine)} [{time.time()-t0:.0f}s]', flush=True)
    arr.flush(); json.dump([list(map(int, q)) for q in mine], open(f'{out}/train_p{k}.json', 'w')); print('done', len(mine), time.time()-t0, flush=True)
