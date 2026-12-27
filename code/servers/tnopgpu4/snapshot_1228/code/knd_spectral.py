"""Grid reference with a high-order scheme for the Vlasov-Poisson runs of knd_vlasov.py (is the low saturation energy of the grids a resolution effect or an effect of multilinear interpolation?).
Same physics, splitting and field as there: Strang splitting (half drift, kick with the field of the density after the
half drift, half drift), field from the Fourier modes |m_q| <= Kc of the density. Every substep is done exactly in Fourier
space: the drifts as phase shifts along x (periodic), the kick as phase shifts along v (the velocity box is treated as
periodic; for these tests f at the box edge is below 3e-5 of its peak). There is no interpolation error, so what is left
is the splitting error in time and the resolution of the grid. The array is held once, in float32, and transformed slab
by slab, so 256^4 points (17 GB) fit on a 40 GB card.
usage: python knd_spectral.py --tag ts_obl_d2_spec_N128 --d 2 --N 128 --test twostream --pert obl --alpha 1e-3 --k 0.2 --vmax 7 --steps 250"""
import argparse, json, math, os, time, numpy as np, torch

p = argparse.ArgumentParser()
p.add_argument('--tag', required=True); p.add_argument('--d', type=int, default=2); p.add_argument('--N', type=int, default=64)
p.add_argument('--test', default='twostream'); p.add_argument('--pert', default='obl'); p.add_argument('--alpha', type=float, default=1e-3)
p.add_argument('--k', type=float, default=0.2); p.add_argument('--v0', type=float, default=2.4); p.add_argument('--vmax', type=float, default=7.0)
p.add_argument('--dt', type=float, default=0.2); p.add_argument('--steps', type=int, default=250); p.add_argument('--Kc', type=int, default=8)
p.add_argument('--prec', default='f32'); p.add_argument('--out', default='/root/tnop/results/knd'); p.add_argument('--save_every', type=int, default=50)
p.add_argument('--snap', type=int, default=1, help='save the array at the save steps when it has at most --snap_pts points'); p.add_argument('--snap_pts', type=float, default=3e8)
p.add_argument('--hist', type=int, default=0, help='1: save the density modes |m_q| <= Kc after the half drift of every step (the history of the field), for knd_replay.py')
a = p.parse_args(); dev = 'cuda'; torch.set_grad_enabled(False); t_start = time.time()
d, N = a.d, a.N; D = 2*d
k0 = a.k/math.sqrt(d) if a.pert == 'diag' else a.k; Lx = 2*math.pi/k0; vmax = a.vmax; hx = Lx/N; dv = 2*vmax/N; dt = a.dt; Kc = a.Kc
rdt = torch.float64 if a.prec == 'f64' else torch.float32; cdt = torch.complex128 if a.prec == 'f64' else torch.complex64
xs = torch.arange(N, device=dev, dtype=torch.float64)*hx; vs = -vmax + torch.arange(N, device=dev, dtype=torch.float64)*dv
kx = 2*math.pi*torch.fft.fftfreq(N, d=hx, dtype=torch.float64).to(dev)          # 2 pi m / Lx
kv = 2*math.pi*torch.fft.fftfreq(N, d=dv, dtype=torch.float64).to(dev)          # 2 pi n / (2 vmax)
mi = torch.round(torch.fft.fftfreq(N, dtype=torch.float64)*N).long().to(dev)    # integer mode numbers
cell = hx**d*dv**d; R = a.out; os.makedirs(f'{R}/snap', exist_ok=True)

def view(t, dim, nd):
    s = [1]*nd; s[dim] = t.shape[0]; return t.view(s)

# ---- initial condition, slab by slab along x_1
def f0_slab(i):
    nd = D - 1
    X = [torch.full([1]*nd, float(xs[i]), device=dev, dtype=torch.float64)] + [view(xs, q-1, nd) for q in range(1, d)]
    V = [view(vs, d-1+q, nd) for q in range(d)]
    if a.test == 'landau': g = torch.exp(-sum(v*v for v in V)/2)
    else: g = 0.5*(torch.exp(-(V[0]-a.v0)**2/2) + torch.exp(-(V[0]+a.v0)**2/2))*torch.exp(-sum(v*v for v in V[1:])/2) if d > 1 else 0.5*(torch.exp(-(V[0]-a.v0)**2/2) + torch.exp(-(V[0]+a.v0)**2/2))
    if a.pert == 'sum': pr = sum(torch.cos(k0*x) for x in X)
    elif a.pert == 'x1': pr = torch.cos(k0*X[0])
    elif a.pert == 'diag': pr = torch.cos(k0*sum(X))
    elif a.pert == 'mix': pr = sum(torch.cos(k0*x) for x in X) + (torch.cos(k0*sum(X)) if d > 1 else 0)
    elif a.pert == 'obl': pr = torch.cos(k0*X[0]) + sum(torch.cos(k0*(X[0] + X[q])) for q in range(1, d))
    elif a.pert == 'ob2': pr = torch.cos(k0*(X[0] + X[1]))
    else: raise ValueError(a.pert)
    return ((2*math.pi)**(-d/2)*g*(1 + a.alpha*pr)).expand([N]*nd)

f = torch.empty([N]*D, dtype=rdt, device=dev)
for i in range(N): f[i] = f0_slab(i).to(rdt)

# ---- density modes and field
vdims = tuple(range(d, D)); xdims = tuple(range(d))
M = torch.stack(torch.meshgrid(*[mi]*d, indexing='ij'))                          # (d, N.., N..) mode numbers
K = torch.stack(torch.meshgrid(*[kx]*d, indexing='ij')); K2 = (K**2).sum(0)
keep = (M.abs() <= Kc).all(0) & (K2 > 0); invK2 = torch.where(keep, 1/K2.clamp_min(1e-300), torch.zeros_like(K2))
mm_ = torch.arange(-Kc, Kc+1, device=dev); hidx = tuple((torch.cartesian_prod(*[mm_]*d).reshape(-1, d) % N).T); H = []
def save_hist():
    os.makedirs(f'{R}/hist', exist_ok=True); np.save(f'{R}/hist/{a.tag}_rhoh.npy', torch.stack(H).numpy())
def modes(f):
    rho = torch.stack([f[i].sum(dim=tuple(range(d-1, D-1)), dtype=torch.float64) for i in range(N)])*dv**d    # density on the x grid, slab by slab
    return torch.fft.fftn(rho)/N**d                                               # same normalisation as knd_vlasov.dense_modes
def field(rh):
    Eh = 1j*K*(rh*invK2)[None]; E = (torch.fft.ifftn(Eh, dim=tuple(range(1, d+1)))*N**d).real
    return E, float(0.5*Lx**d*((Eh.abs()**2).sum()))

# ---- the three substeps, exact in Fourier space
def drift(f, h):
    """f(x, v) <- f(x - h v, v), slab by slab along v_1"""
    nd = D - 1
    for j in range(N):
        s = f.select(d, j); F = torch.fft.fftn(s.to(cdt), dim=xdims)
        F *= torch.exp(-1j*h*float(vs[j])*view(kx, 0, nd)).to(cdt)
        for q in range(1, d): F *= torch.exp(-1j*h*view(kx, q, nd)*view(vs, d-1+q, nd)).to(cdt)
        s.copy_(torch.fft.ifftn(F, dim=xdims).real)
def kick(f, E, h):
    """f(x, v) <- f(x, v + h E(x)), slab by slab along x_1 (electrons: dv/dt = -E)"""
    sd = tuple(range(d-1, D-1))
    for i in range(N):
        s = f[i]; F = torch.fft.fftn(s.to(cdt), dim=sd)
        for q in range(d):
            Eq = E[q][i].reshape(list(E[q][i].shape) + [1]*d); F *= torch.exp(1j*h*Eq*view(kv, d-1+q, D-1)).to(cdt)
        s.copy_(torch.fft.ifftn(F, dim=sd).real)
def diag(f):
    s2 = 0.0; marg = torch.zeros(d, N, dtype=torch.float64, device=dev)
    for i in range(N):
        fi = f[i].double(); s2 += float((fi*fi).sum())
        for q in range(d): marg[q] += fi.sum(dim=[x for x in range(D-1) if x != d-1+q])
    return dict(mass=float(marg[0].sum())*cell/Lx**d, l2=math.sqrt(s2*cell), ke=0.5*sum(float((marg[q]*vs*vs).sum()) for q in range(d))*cell)

log = dict(args=vars(a), N=N, d=d, D=D, state='spectral', grid_points=float(N)**D, Lx=Lx, k0=k0, hx=hx, dv=dv, steps=[], sec=[], peak_GB=[])
out_json = f'{R}/{a.tag}.json'
track = {1: [[1]], 2: [[1, 0], [0, 1], [1, 1], [2, 0], [1, -1]], 3: [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 1, 1], [2, 0, 0]]}[d]
for n in range(a.steps+1):
    rh0 = modes(f); _, ee = field(rh0); rec = diag(f); rec.update(step=n, t=n*dt, ee=ee)
    rec['modes'] = [[float(rh0[tuple(int(m) % N for m in t_)].real), float(rh0[tuple(int(m) % N for m in t_)].imag)] for t_ in track]
    if n == 0: log['mass0'] = rec['mass']
    if a.snap and n % a.save_every == 0 and float(N)**D <= a.snap_pts: np.save(f'{R}/snap/{a.tag}_s{n}.npy', f.cpu().numpy().astype(np.float32))
    if n % a.save_every == 0:      # the (x_1, v_1) plane through x_q = 0 and v_q = 0 for q > 1, as in knd_vlasov.py (at most 512 x 512 points)
        os.makedirs(f'{R}/slices', exist_ok=True); ns = min(N, 512); st_ = N//ns; ix = (slice(None),) + (0,)*(d-1) + (slice(None),) + (N//2,)*(d-1)
        np.save(f'{R}/slices/{a.tag}_s{n}_xv.npy', f[ix][::st_, ::st_].float().cpu().numpy())
    if n < a.steps:
        torch.cuda.synchronize(); t0 = time.time(); torch.cuda.reset_peak_memory_stats()
        drift(f, 0.5*dt); rh_h = modes(f); Eg, ee_h = field(rh_h); kick(f, Eg, dt); drift(f, 0.5*dt)
        if a.hist: H.append(rh_h[hidx].cpu())
        torch.cuda.synchronize(); log['sec'].append(time.time()-t0); log['peak_GB'].append(torch.cuda.max_memory_allocated()/2**30); rec['ee_half'] = ee_h
    log['steps'].append(rec); log['wall'] = time.time() - t_start
    print(json.dumps({k_: (float(f'{v_:.6g}') if isinstance(v_, float) else v_) for k_, v_ in rec.items() if k_ != 'modes'}), flush=True)
    if n % 10 == 0 or n == a.steps: json.dump(log, open(out_json, 'w'))
    if a.hist and H and (n % a.save_every == 0 or n == a.steps): save_hist()
    if not math.isfinite(ee) or ee > 1e12: break
log['wall'] = time.time() - t_start; log['finished'] = bool(len(log['steps']) == a.steps+1); json.dump(log, open(out_json, 'w'))
