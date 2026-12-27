"""2D2V Vlasov-Poisson two-stream instability (electrons, uniform ions) with backward semi-Lagrangian Strang steps.
  f_t + v.grad_x f - E.grad_v f = 0,  div E = 1 - rho,  x in [0,10pi)^2 periodic,  v in [-7,7)^2.
state 'dense': the N^4 array on the GPU.   state 'qtt': a quantics tensor train (L = log2 N sites of dimension 16)
moved by cross interpolation along the characteristics; the N^4 grid is never formed. The field needs only the
low Fourier modes of the density after the half drift, which are contractions of the train with product states."""
import argparse, json, math, time, os, numpy as np, torch
from qtt import tt_cross, tt_cross_os, tt_round, tt_eval, tt_params, tt_bonds
from qttd import digits_from_idx, idx_from_digits, tt_svd_d, tt_dense_d, tt_planewave
from common import sample_periodic
p = argparse.ArgumentParser()
p.add_argument('--N', type=int, required=True); p.add_argument('--state', default='qtt'); p.add_argument('--rank', type=int, default=64)
p.add_argument('--chi', type=int, default=48); p.add_argument('--eps', type=float, default=2e-3); p.add_argument('--renorm', type=int, default=1); p.add_argument('--steps', type=int, default=100); p.add_argument('--dt', type=float, default=0.2)
p.add_argument('--tag', required=True); p.add_argument('--Kc', type=int, default=8); p.add_argument('--ref', default=None); p.add_argument('--save_every', type=int, default=25)
a = p.parse_args(); dev = 'cuda'; R = '/root/tnop/results'; os.makedirs(f'{R}/vlasov', exist_ok=True)
N = a.N; L = int(math.log2(N)); D = 4; Lx = 10*math.pi; k0 = 2*math.pi/Lx; vmax = 7.0; v0 = 2.4; hx = Lx/N; dv = 2*vmax/N; dt = a.dt; Kc = a.Kc; Ng = 128
def phys(idx):
    idx = idx.double(); return torch.stack([idx[:, 0]*hx, idx[:, 1]*hx, -vmax + idx[:, 2]*dv, -vmax + idx[:, 3]*dv], 1)
def f0(P):
    x, y, vx, vy = P[:, 0], P[:, 1], P[:, 2], P[:, 3]
    return (0.25/math.pi)*(torch.exp(-(vx-v0)**2/2) + torch.exp(-(vx+v0)**2/2))*torch.exp(-vy**2/2)*(1 + 0.02*torch.cos(k0*x) + 0.02*torch.cos(k0*(x+y)) + 0.02*torch.cos(k0*y))
m = torch.arange(-Kc, Kc+1, device=dev); MX, MY = torch.meshgrid(m, m, indexing='ij'); mx, my = MX.reshape(-1), MY.reshape(-1); kx, ky = k0*mx, k0*my
def field(rho_hat):
    """rho_hat (M,) complex, Fourier coefficients of the density for modes (mx,my) -> E on an Ng^2 grid, electric energy"""
    k2 = kx**2 + ky**2; inv = torch.where(k2 > 0, 1/k2.clamp_min(1e-12), torch.zeros_like(k2))
    Ex, Ey = 1j*kx*rho_hat*inv, 1j*ky*rho_hat*inv; A = torch.zeros(2, Ng, Ng, dtype=torch.complex128, device=dev)
    A[0, mx % Ng, my % Ng] = Ex; A[1, mx % Ng, my % Ng] = Ey
    return (torch.fft.ifft2(A)*Ng*Ng).real.float(), float(0.5*Lx*Lx*((Ex.abs()**2 + Ey.abs()**2).sum()))
def backmap(P, Eg):
    """P (M,4) float64 arrival points -> departure points (M,4): half drift, kick, half drift, backwards in time"""
    X1 = P[:, :2] - 0.5*dt*P[:, 2:]
    E1 = sample_periodic(Eg[None], (torch.remainder(X1, Lx)*(2*math.pi/Lx)).float()[None, :, None, :], 'bilinear')[0, :, :, 0].T.double()
    V = P[:, 2:] + dt*E1
    return torch.cat([X1 - 0.5*dt*V, V], 1)
def corners(Q):
    """multilinear interpolation data at departure points Q: integer corner indices (M,16,4), weights (M,16)"""
    g = torch.cat([torch.remainder(Q[:, :2], Lx)/hx, (Q[:, 2:] + vmax)/dv], 1); i0 = torch.floor(g).long(); t = (g - i0).float()
    b = torch.stack([((torch.arange(16, device=dev) >> (3-q)) & 1) for q in range(4)], 1)                    # (16,4)
    idx = i0[:, None, :] + b[None]; w = torch.where(b[None].bool(), t[:, None, :], 1 - t[:, None, :]).prod(-1)
    idx[..., :2] = torch.remainder(idx[..., :2], N); ok = ((idx[..., 2:] >= 0) & (idx[..., 2:] < N)).all(-1)
    idx[..., 2:] = idx[..., 2:].clamp(0, N-1)
    return idx, w*ok
log = dict(args=vars(a), N=N, grid_points=float(N)**4, steps=[]); J = None; cst = {}
ph_half = torch.stack([kx*hx, ky*hx, kx*0.5*dt*dv, ky*0.5*dt*dv], 1); glob = torch.exp(1j*(kx+ky)*0.5*dt*vmax)*(dv*dv/N**2)
with torch.no_grad():
    if a.state == 'dense':
        ar = torch.arange(N, device=dev); f = torch.cat([f0(phys(torch.cat([torch.full((N**3, 1), i, device=dev), torch.cartesian_prod(ar, ar, ar)], 1))) for i in range(N)]).reshape(N, N, N, N).float()
        vv = (-vmax + ar.double()*dv)
    else:
        t0 = time.time(); cores, J, nev = tt_cross(lambda dg: f0(phys(idx_from_digits(dg, D))), L, [a.rank]*(L-1), sweeps=2, dev=dev, d=16); cores = tt_round(cores, a.chi, a.eps)
        print(f'initial condition: {nev} evaluations = {nev/float(N)**4:.2e} of the grid, bonds {tt_bonds(cores)}, {time.time()-t0:.0f}s', flush=True)
    for n in range(a.steps+1):
        # ---- density modes after the half drift, field
        if a.state == 'dense':
            F = torch.fft.fft2(f.double(), dim=(0, 1))[mx % N, my % N]                                            # (M,N,N) over (vx,vy)
            rho_hat = (F*torch.exp(-1j*0.5*dt*(kx[:, None, None]*vv[None, :, None] + ky[:, None, None]*vv[None, None, :]))).sum((1, 2))*(dv*dv/N**2)
        else:
            rho_hat = tt_planewave(cores, ph_half)*glob
        Eg, ee = field(rho_hat); rec = dict(step=n, t=n*dt, electric_energy=ee, mass=float(rho_hat[(mx == 0) & (my == 0)].real))
        if a.state == 'dense':
            rec['l2'] = float(torch.linalg.vector_norm(f))
            if n % a.save_every == 0:
                for eps in (0.03, 0.01):
                    c, _ = tt_svd_d(f, eps=eps); rec[f'need_chi_{eps}'] = max(tt_bonds(c)); rec[f'need_params_{eps}'] = tt_params(c)
                np.save(f'{R}/vlasov/{a.tag}_s{n}.npy', f.cpu().numpy().astype(np.float16)); np.save(f'{R}/vlasov/{a.tag}_s{n}_xvx.npy', f[:, 0, :, N//2].cpu().numpy())
        else:
            rec.update(params=tt_params(cores), chi=max(tt_bonds(cores)), bonds=tt_bonds(cores))
            if n % a.save_every == 0:
                ar = torch.arange(N if N <= 1024 else 1024, device=dev)*(1 if N <= 1024 else N//1024); XI, VI = torch.meshgrid(ar, ar, indexing='ij')
                sl = tt_eval([c.float() for c in cores], digits_from_idx(torch.stack([XI.reshape(-1), torch.zeros_like(XI.reshape(-1)), VI.reshape(-1), torch.full_like(XI.reshape(-1), N//2)], 1), L), chunk=max(1024, int(1e8/a.chi**2)))
                np.save(f'{R}/vlasov/{a.tag}_s{n}_xvx.npy', sl.reshape(len(ar), len(ar)).cpu().numpy())
                if a.ref and os.path.exists(f'{R}/vlasov/{a.ref}_s{n}.npy'):
                    ref = torch.tensor(np.load(f'{R}/vlasov/{a.ref}_s{n}.npy').astype(np.float32)).to(dev); q = tt_dense_d([c.float() for c in cores], D)
                    rec['err_vs_dense'] = float(torch.linalg.vector_norm(q-ref)/torch.linalg.vector_norm(ref)); rec['best_rank_err'] = tt_svd_d(ref, chi=a.chi)[1]; del ref, q
        log['steps'].append(rec); print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in rec.items() if k != 'bonds'}), flush=True)
        json.dump(log, open(f'{R}/vlasov_{a.tag}.json', 'w'))
        if n == a.steps: break
        # ---- one step
        torch.cuda.synchronize(); t0 = time.time(); torch.cuda.reset_peak_memory_stats()
        if a.state == 'dense':
            out = []; flat = f.reshape(-1); ar = torch.arange(N, device=dev); rest = torch.cartesian_prod(ar, ar, ar)
            for i in range(N):
                idx, w = corners(backmap(phys(torch.cat([torch.full((N**3, 1), i, device=dev), rest], 1)), Eg))
                out.append((flat[((idx[..., 0]*N + idx[..., 1])*N + idx[..., 2])*N + idx[..., 3]]*w).sum(1))
            f = torch.cat(out).reshape(N, N, N, N)
        else:
            c32 = [c.float() for c in cores]; ch = max(1024, int(1e8/max(max(tt_bonds(cores)), 8)**2)); rk = [min(a.rank, b_ + 8) for b_ in tt_bonds(cores)]
            def fun(dg):
                res = []
                for b0 in range(0, dg.shape[0], 65536):
                    idx, w = corners(backmap(phys(idx_from_digits(dg[b0:b0+65536], D)), Eg))
                    res.append((tt_eval(c32, digits_from_idx(idx.reshape(-1, 4), L), chunk=ch).reshape(-1, 16)*w).sum(1).double())
                return torch.cat(res)
            cores, J, nev = tt_cross_os(fun, L, rk, J=J, sweeps=1, dev=dev, d=16); cores = tt_round(cores, a.chi, a.eps); log['evals_per_step'] = nev
            if a.renorm:      # keep the total mass at one
                mass = float(tt_planewave(cores, torch.zeros(1, 4, device=dev)).real)*dv*dv/N**2; cores[0] = cores[0]/mass
        torch.cuda.synchronize(); log.setdefault('sec', []).append(time.time()-t0); log.setdefault('peak_GB', []).append(torch.cuda.max_memory_allocated()/2**30)
json.dump(log, open(f'{R}/vlasov_{a.tag}.json', 'w'))
