"""Read the distribution of a Vlasov-Poisson run along the stored history of its field (question of 12-27: how much of a
kinetic simulation is in the history of its field, and how much in the state that the solver carries?).
knd_spectral.py, knd_dlra.py and knd_vlasov.py save, with --hist 1, the density modes |m_q| <= Kc that define the electric
field of every step, (2 Kc + 1)^d complex numbers per step. Nothing else of the run is used here. The distribution is constant
along characteristics, so its value at any point of phase space and any time t_n is the initial condition, which is known
in closed form, read at the foot of the characteristic,
    f(x, v, t_n) = f0(Phi_0 o Phi_1 o ... o Phi_{n-1} (x, v)),
where Phi_j is the backward Strang step of the solvers (half drift, kick with the stored field, half drift). The field is
evaluated at the scattered points by its Fourier sum, so there is no interpolation and no grid in phase space.
modes:
  plane : the (x_1, v_1) plane through x_q = 0, v_q = 0 (q > 1) on M x M points, or a window of it (--win x0 x1 v0 v1)
  grid  : all N^D points of the grid, compared with the snapshot of a reference run (relative L2 difference; d <= 2)
  sample: P random points of the N^D grid, compared with the snapshot of a reference run
  disp  : distance between the feet of the characteristics of two histories (--hist2) from the points of the plane
  density: density modes of the distribution read along the history against the stored modes of the same step (no reference)
usage: python knd_replay.py --tag rp_x --hist .../hist/ts_obl_d2_dlra_N64_r16_n4h_rhoh.npy --hstep 0.05 --d 2 --mode grid --N 64 \
           --ref ts_obl_d2_spec_N64_dt05 --ref_dt 0.05 --t 40"""
import argparse, json, math, os, time, numpy as np, torch

p = argparse.ArgumentParser()
p.add_argument('--tag', required=True); p.add_argument('--hist', required=True); p.add_argument('--hstep', type=float, required=True, help='time per entry of the history')
p.add_argument('--d', type=int, default=2); p.add_argument('--Kc', type=int, default=8); p.add_argument('--mmax', type=int, default=None, help='use only the modes |m_q| <= mmax of the history')
p.add_argument('--tsub', type=int, default=1, help='use every tsub-th entry of the history, with a step tsub times longer')
p.add_argument('--test', default='twostream'); p.add_argument('--pert', default='obl'); p.add_argument('--alpha', type=float, default=1e-3)
p.add_argument('--k', type=float, default=None); p.add_argument('--v0', type=float, default=2.4); p.add_argument('--vmax', type=float, default=None)
p.add_argument('--t', type=float, nargs='+', required=True); p.add_argument('--mode', default='plane')
p.add_argument('--M', type=int, default=512); p.add_argument('--win', type=float, nargs=4, default=None)
p.add_argument('--N', type=int, default=64); p.add_argument('--P', type=int, default=1000000); p.add_argument('--seed', type=int, default=0)
p.add_argument('--ref', default=None); p.add_argument('--ref_dt', type=float, default=0.05); p.add_argument('--ref_dir', default='/root/tnop/results/knd_d/snap')
p.add_argument('--out', default='/root/tnop/results/replay'); p.add_argument('--chunk', type=int, default=None)
p.add_argument('--hist2', default=None, help="mode 'disp': a second field history; the distance between the feet of the characteristics of the two histories is measured"); p.add_argument('--hstep2', type=float, default=None)
a = p.parse_args(); dev = 'cuda'; torch.set_grad_enabled(False); t_start = time.time(); torch.set_num_threads(1)
if a.k is None: a.k = 0.5 if a.test == 'landau' else 0.2
if a.vmax is None: a.vmax = 6.0 if a.test == 'landau' else 7.0
d = a.d; D = 2*d; Kc = a.Kc; nm = 2*Kc + 1; k0 = a.k/math.sqrt(d) if a.pert == 'diag' else a.k; Lx = 2*math.pi/k0; vmax = a.vmax
os.makedirs(a.out, exist_ok=True)

# ---- the history: density modes -> Fourier coefficients of the field, (n, d, nm, .., nm)
mm = torch.arange(-Kc, Kc+1, device=dev); mvec = torch.cartesian_prod(*[mm]*d).reshape(-1, d); kvec = k0*mvec.double(); k2 = (kvec**2).sum(1)
inv = torch.where(k2 > 0, 1/k2.clamp_min(1e-300), torch.zeros_like(k2))
if a.mmax is not None: inv = inv*(mvec.abs() <= a.mmax).all(1)
rho = torch.from_numpy(np.load(a.hist)).to(dev).to(torch.complex128)
if a.tsub > 1: rho = rho[a.tsub//2::a.tsub]                                      # the entry nearest the middle of each long step
h = a.hstep*a.tsub
EH = (1j*kvec.T[None]*(rho*inv)[:, None, :]).reshape([rho.shape[0], d] + [nm]*d)
mmf = mm.double()
def E_at(Eh, X):
    """field with coefficients Eh (d, nm, .., nm) at the points X (P, d) -> (P, d)"""
    ph = [torch.exp(1j*k0*X[:, q, None]*mmf[None, :]) for q in range(d)]
    if d == 1: out = (Eh[:, None, :]*ph[0][None]).sum(-1)
    elif d == 2: out = ((ph[0] @ Eh)*ph[1][None]).sum(-1)
    else:
        T = (ph[0] @ Eh.reshape(d, nm, nm*nm)).reshape(d, -1, nm, nm); T = (T*ph[1][None, :, :, None]).sum(2); out = (T*ph[2][None]).sum(-1)
    return out.real.T
def f0(X, V):
    if a.test == 'landau': g = torch.exp(-(V**2).sum(1)/2)
    else: g = 0.5*(torch.exp(-(V[:, 0]-a.v0)**2/2) + torch.exp(-(V[:, 0]+a.v0)**2/2))*torch.exp(-(V[:, 1:]**2).sum(1)/2)
    if a.pert == 'sum': pr = torch.cos(k0*X).sum(1)
    elif a.pert == 'x1': pr = torch.cos(k0*X[:, 0])
    elif a.pert == 'diag': pr = torch.cos(k0*X.sum(1))
    elif a.pert == 'mix': pr = torch.cos(k0*X).sum(1) + (torch.cos(k0*X.sum(1)) if d > 1 else 0)
    elif a.pert == 'obl': pr = torch.cos(k0*X[:, 0]) + sum(torch.cos(k0*(X[:, 0] + X[:, q])) for q in range(1, d))
    elif a.pert == 'ob2': pr = torch.cos(k0*(X[:, 0] + X[:, 1]))
    else: raise ValueError(a.pert)
    return (2*math.pi)**(-d/2)*g*(1 + a.alpha*pr)
CH = a.chunk or {1: 2**22, 2: 2**21, 3: 2**17}[d]
def feet(Pt, n, EHx=None, hx_=None):
    """the feet at time 0 of the characteristics that arrive at the points Pt (P, D) at time n h"""
    EHx = EH if EHx is None else EHx; hh = h if hx_ is None else hx_; out = torch.empty_like(Pt)
    for c0 in range(0, Pt.shape[0], CH):
        X = Pt[c0:c0+CH, :d].clone(); V = Pt[c0:c0+CH, d:].clone()
        for j in range(n-1, -1, -1):
            X -= 0.5*hh*V; V += hh*E_at(EHx[j], X); X -= 0.5*hh*V
        out[c0:c0+CH, :d] = X; out[c0:c0+CH, d:] = V
    return out
def read(Pt, n):
    """the distribution at the points Pt (P, D) at time n h"""
    Ft = feet(Pt, n); return f0(Ft[:, :d], Ft[:, d:])
if a.hist2:
    rho2 = torch.from_numpy(np.load(a.hist2)).to(dev).to(torch.complex128); h2 = a.hstep2 or a.hstep
    EH2 = (1j*kvec.T[None]*(rho2*inv)[:, None, :]).reshape([rho2.shape[0], d] + [nm]*d)

log = dict(args=vars(a), Lx=Lx, k0=k0, h=h, entries=int(rho.shape[0]), numbers_per_step=2*int((inv != 0).sum()), res=[]); out_json = f'{a.out}/{a.tag}.json'
for t in a.t:
    n = int(round(t/h)); assert n <= rho.shape[0], f'history has {rho.shape[0]} entries, {n} needed'
    torch.cuda.synchronize(); t0 = time.time(); rec = dict(t=t, n=n)
    if a.mode == 'disp':
        M = a.M; x0, x1, v0, v1 = a.win if a.win else (0.0, Lx, -vmax, vmax)
        xs = x0 + torch.arange(M, device=dev, dtype=torch.float64)*(x1 - x0)/M; vs = v0 + torch.arange(M, device=dev, dtype=torch.float64)*(v1 - v0)/M
        Pt = torch.zeros(M*M, D, dtype=torch.float64, device=dev); XX, VV = torch.meshgrid(xs, vs, indexing='ij'); Pt[:, 0] = XX.reshape(-1); Pt[:, d] = VV.reshape(-1)
        F1 = feet(Pt, n); F2 = feet(Pt, int(round(t/h2)), EH2, h2); dX = F2[:, :d] - F1[:, :d]; dX = dX - Lx*torch.round(dX/Lx); dV = F2[:, d:] - F1[:, d:]
        f1 = f0(F1[:, :d], F1[:, d:]); f2 = f0(F2[:, :d], F2[:, d:]); w = f1*f1; W = float(w.sum())
        g = f1.reshape(M, M); gx = (torch.roll(g, -1, 0) - torch.roll(g, 1, 0))/(2*(x1 - x0)/M); gv = (torch.roll(g, -1, 1) - torch.roll(g, 1, 1))/(2*(v1 - v0)/M)
        dd = torch.sqrt((dX**2).sum(1) + (dV**2).sum(1)); o_ = torch.argsort(dd); cw = torch.cumsum(w[o_], 0)/W
        rec.update(d_med=float(dd[o_][int(torch.searchsorted(cw, torch.tensor(0.5, dtype=cw.dtype, device=dev)))]), d_p90=float(dd[o_][min(int(torch.searchsorted(cw, torch.tensor(0.9, dtype=cw.dtype, device=dev))), dd.numel()-1)]),
                   frac_gt01=float(w[dd > 0.1].sum())/W, frac_gt1=float(w[dd > 1.0].sum())/W)
        rec.update(M=M, dx=math.sqrt(float((w*(dX**2).sum(1)).sum())/W), dv=math.sqrt(float((w*(dV**2).sum(1)).sum())/W), dx_plain=float((dX**2).sum(1).mean().sqrt()), dv_plain=float((dV**2).sum(1).mean().sqrt()),
                   diff=float(torch.linalg.vector_norm(f2 - f1)/torch.linalg.vector_norm(f1)), kx=float(torch.linalg.vector_norm(gx)/torch.linalg.vector_norm(g)), kv=float(torch.linalg.vector_norm(gv)/torch.linalg.vector_norm(g)),
                   lin=float(torch.linalg.vector_norm(dX[:, 0]*gx.reshape(-1) + dV[:, 0]*gv.reshape(-1))/torch.linalg.vector_norm(g)))
    elif a.mode == 'density':
        # a check that needs no reference: the density of the distribution read along the history, after the half drift of step n,
        # against the density modes that the solver stored for that step. N points per space dimension, M per velocity dimension.
        Nx, Nv = a.N, a.M; hxq = Lx/Nx; dvq = 2*vmax/Nv; assert n < rho.shape[0] and a.tsub == 1
        xg = torch.arange(Nx, device=dev, dtype=torch.float64)*hxq; vg = -vmax + torch.arange(Nv, device=dev, dtype=torch.float64)*dvq
        XX = torch.cartesian_prod(*[xg]*d).reshape(-1, d); VV = torch.cartesian_prod(*[vg]*d).reshape(-1, d); dens = torch.empty(XX.shape[0], dtype=torch.float64, device=dev); bx = max(1, int(4e6)//VV.shape[0])
        for c0 in range(0, XX.shape[0], bx):
            xb = XX[c0:c0+bx]; Pt = torch.cat([(xb[:, None, :] - 0.5*h*VV[None, :, :]).reshape(-1, d), VV[None].expand(xb.shape[0], -1, -1).reshape(-1, d)], 1)
            dens[c0:c0+bx] = read(Pt, n).reshape(xb.shape[0], -1).sum(1)*dvq**d
        rh = torch.fft.fftn(dens.reshape([Nx]*d))/Nx**d; got = rh[tuple((mvec % Nx).T)]; sel = (k2 > 0) & (mvec.abs() <= min(Kc, Nx//2 - 1)).all(1)
        if a.mmax is not None: sel = sel & (mvec.abs() <= a.mmax).all(1)
        rec.update(Nx=Nx, Nv=Nv, rho_diff=float(torch.linalg.vector_norm((got - rho[n])[sel])/torch.linalg.vector_norm(rho[n][sel])), field_diff=float(torch.linalg.vector_norm(((got - rho[n])*torch.sqrt(inv.double()))[sel])/torch.linalg.vector_norm((rho[n]*torch.sqrt(inv.double()))[sel])),
                   mass=float(dens.mean()))
    elif a.mode == 'plane':
        M = a.M; x0, x1, v0, v1 = a.win if a.win else (0.0, Lx, -vmax, vmax)
        xs = x0 + torch.arange(M, device=dev, dtype=torch.float64)*(x1 - x0)/M; vs = v0 + torch.arange(M, device=dev, dtype=torch.float64)*(v1 - v0)/M
        Pt = torch.zeros(M*M, D, dtype=torch.float64, device=dev); XX, VV = torch.meshgrid(xs, vs, indexing='ij'); Pt[:, 0] = XX.reshape(-1); Pt[:, d] = VV.reshape(-1)
        F = read(Pt, n).reshape(M, M); np.save(f'{a.out}/{a.tag}_t{t:g}_xv.npy', F.float().cpu().numpy())
        rec.update(M=M, win=[x0, x1, v0, v1], max=float(F.max()), min=float(F.min()))
    else:
        N = a.N; hx = Lx/N; dv = 2*vmax/N; ref = np.load(f'{a.ref_dir}/{a.ref}_s{int(round(t/a.ref_dt))}.npy', mmap_mode='r'); assert ref.shape[0] == N
        if a.mode == 'grid':
            num = den = 0.0; sl = N**(D-1); ar = torch.arange(sl, device=dev)
            rest = torch.stack([(ar // N**(D-2-q)) % N for q in range(D-1)], 1)
            for i in range(N):                                                   # slab by slab along x_1
                idx = torch.cat([torch.full((sl, 1), i, device=dev), rest], 1).double()
                F = read(torch.cat([idx[:, :d]*hx, -vmax + idx[:, d:]*dv], 1), n); Fr = torch.from_numpy(np.ascontiguousarray(ref[i])).to(dev).double().reshape(-1)
                num += float(((F - Fr)**2).sum()); den += float((Fr**2).sum())
            rec.update(err_ref=math.sqrt(num/den), points=float(N)**D)
        else:
            g = torch.Generator().manual_seed(a.seed); idx = torch.randint(0, N, (a.P, D), generator=g); idx = idx[np.lexsort(idx.numpy().T[::-1])]
            Fr = torch.from_numpy(np.ascontiguousarray(ref[tuple(idx.numpy().T)])).to(dev).double(); idx = idx.to(dev).double()
            F = read(torch.cat([idx[:, :d]*hx, -vmax + idx[:, d:]*dv], 1), n)
            rec.update(err_ref=float(torch.linalg.vector_norm(F - Fr)/torch.linalg.vector_norm(Fr)), points=a.P)
    torch.cuda.synchronize(); rec['sec'] = time.time() - t0; log['res'].append(rec); print(json.dumps(rec), flush=True); json.dump(log, open(out_json, 'w'))
log['wall'] = time.time() - t_start; log['finished'] = True; json.dump(log, open(out_json, 'w'))
