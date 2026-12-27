"""When does a coarse flow map suffice? (the transfer of the coarse map was shown only on
flows with the spectrum and the step of the training set.)
The fine vorticity of a simulation is moved over one step tau by the map of a pseudo-spectral solver on Nc x Nc points
(padded product, as coarseNcp in b2d_eval.py), for several tau, Nc and flows with different energy-containing scales.
Next to the error of the moved field this script measures the two quantities that should set it:
    delta   r.m.s. distance between the coarse map and the map integrated inside the simulation (gen_decay.py --maps)
    k_w     |grad w|_rms / w_rms of the moved field (inverse of its gradient scale)
and the velocity that the coarse grid does not hold, u_> (r.m.s. over the modes with max(|kx|,|ky|) >= Nc/2).
If the error of a flow-map simulation is a displacement, then  error^2 ~ floor^2 + (delta k_w)^2 / 2  and  delta ~ tau u_>,
where floor is the error with the map of the simulation itself (interpolation and the splitting of viscosity).
With --extrap 1 two more maps without a solver are added at every step: the frozen velocity and the velocity extrapolated
linearly in time from the frames at the start of the step and one step earlier (two time levels, as in semi-Lagrangian models).
usage: python b2d_rule.py --tests N1024_kp6 N1024_kp12 N1024_kp24 --Ncs 16 32 64 128 256 --strides 1 2 4 8 16 --tag rule"""
import argparse, json, math, os, time, numpy as np, torch
torch.set_num_threads(1)
from common import load_frames, rel_l2, wavenumbers, sample_periodic, grid_points, diffuse
from models import FlowMapNO
from b2d_models import CoarseSolverPad, CoarseSolverPadF
p = argparse.ArgumentParser()
p.add_argument('--tag', required=True); p.add_argument('--tests', nargs='+', required=True); p.add_argument('--root', default='/root/tnop/data/decay')
p.add_argument('--Ncs', type=int, nargs='+', default=[16, 32, 64, 128, 256]); p.add_argument('--strides', type=int, nargs='+', default=[1, 2, 4, 8, 16])
p.add_argument('--max_traj', type=int, default=4); p.add_argument('--max_starts', type=int, default=8); p.add_argument('--ckpt', default='lagA')
p.add_argument('--out', default='/root/tnop/results/rule'); p.add_argument('--extrap', type=int, default=0); p.add_argument('--no_operator', type=int, default=0)
a = p.parse_args(); dev = 'cuda'; torch.set_grad_enabled(False); os.makedirs(a.out, exist_ok=True); R = '/root/tnop/results'; F = f'{a.out}/{a.tag}.json'
out = json.load(open(F)) if os.path.exists(F) else {}

class ExtrapMap(FlowMapNO):
    """no learning and no solver: the coarse stream function at stage k is that of the start of the step plus (k + 1/2)/K of its change over the previous step"""
    def velocities(s, w, nu=None):
        from common import resample_hat
        wh, kx, ky, k2, k2i = s.coarse(w); whp = s.coarse(s.wprev)[0]; psi = wh*k2i; psip = whp*k2i; s.src = None
        ph = torch.stack([psi + ((k + 0.5)/s.K)*(psi - psip) for k in range(s.K)], 1)
        return torch.fft.ifft2(resample_hat(torch.stack([1j*ky*ph, -1j*kx*ph], 2), 4*s.Nc)).real
def dns_map(eta, N):
    """compose the interval displacements eta (m, 2, N, N), earliest first, into the backward map over the m intervals -> (1, N, N, 2)"""
    X = grid_points(N, dev, 1).double()
    for e in reversed(eta):                                                       # latest interval first
        X = X + sample_periodic(e[None], X.float(), 'bicubic').permute(0, 2, 3, 1).double()
    return X
def pull(w, X, nu, dt):
    nd = 0.5*dt*nu; return diffuse(sample_periodic(diffuse(w, nd)[:, None], X.float(), 'bicubic')[:, 0], nd)
def grad(w):
    N = w.shape[-1]; kx, ky = wavenumbers(N, dev); wh = torch.fft.fft2(w.double()); return torch.stack([torch.fft.ifft2(1j*kx*wh).real, torch.fft.ifft2(1j*ky*wh).real], -1)
def spectra(w, Ncs):
    """k_w and the unresolved r.m.s. velocity for every coarse grid"""
    N = w.shape[-1]; kx, ky = wavenumbers(N, dev); k2 = kx**2 + ky**2; wh = torch.fft.fft2(w.double())/N**2; e = wh.abs()**2
    Z = float(e.sum()); kw = math.sqrt(float((k2*e).sum())/Z); eu = torch.where(k2 > 0, e/k2.clamp_min(1e-12), torch.zeros_like(e)); km = torch.maximum(kx.abs(), ky.abs())
    kr = torch.sqrt(k2); est = {}
    for Nc in Ncs:                                                            # power law fitted to the energy per mode on the shells Nc/4 <= |k| < Nc/2, which lie inside the coarse box, extended to the modes outside it
        sh = (kr >= Nc/4) & (kr < Nc/2); out_ = km >= Nc/2
        if int(sh.sum()) < 8 or not bool(out_.any()): est[Nc] = float('nan'); continue
        lk = torch.log(kr[sh].double()); le = torch.log(eu[sh].double().clamp_min(1e-300)); A = torch.stack([lk, torch.ones_like(lk)], 1); sol_ = torch.linalg.lstsq(A, le[:, None]).solution[:, 0]
        est[Nc] = math.sqrt(float(torch.exp(sol_[1] + sol_[0]*torch.log(kr[out_].double())).sum()))
    return kw, math.sqrt(Z), math.sqrt(float(eu.sum())), {Nc: math.sqrt(float(eu[km >= Nc/2].sum())) for Nc in Ncs}, est

for test in a.tests:
    meta = json.load(open(f'{a.root}/{test}/meta.json')); N, nu, dts = meta['N'], meta['nu'], meta['dt_save']
    data = load_frames(f'{a.root}/{test}', 1, a.max_traj, mmap=True); ntraj, T = data.shape[:2]
    import glob; mf = sorted(glob.glob(f'{a.root}/{test}/map_*.npy'))[:a.max_traj]; maps = [np.load(f, mmap_mode='r') for f in mf]
    o = out.setdefault(test, dict(N=N, nu=nu, dt_save=dts, kp=meta.get('kp'), ntraj=ntraj, runs={})); t0 = time.time()
    for st in a.strides:
        tau = dts*st; starts = list(range(0, T - st, st))[:a.max_starts]
        forcing = dict(kf=meta['kf'], alpha=meta['alpha']) if meta.get('kf') else None            # forced flow: the coarse solver carries the forcing; only the displacement is then meaningful here, because pull() does not add the forcing along the path
        nets = {f'coarse{Nc}p': (CoarseSolverPadF(tau, Nc, forcing=forcing) if forcing else CoarseSolverPad(tau, Nc)).to(dev).eval() for Nc in a.Ncs if Nc <= N}
        if abs(tau - 0.5) < 1e-9 and a.ckpt and not a.no_operator and not forcing:
            cfg = json.load(open(f'{R}/{a.ckpt}.json'))['args']; net = FlowMapNO(tau, cfg['Nc'], cfg['K'], cfg['width'] or 32, cfg['modes'] or 16).to(dev).eval()
            net.load_state_dict(torch.load(f'{R}/{a.ckpt}.pt'), strict=False); nets['operator'] = net
            nets['frozen'] = FlowMapNO(tau, 64, 4, learn=False).to(dev).eval()
        if a.extrap:
            nets['frozen'] = FlowMapNO(tau, 64, 4, learn=False).to(dev).eval(); nets['extrap'] = ExtrapMap(tau, 64, 4, learn=False).to(dev).eval(); starts = [j for j in starts if j >= st]
        rec = {k: dict(err=[], delta=[], lin=[]) for k in nets}; rec.update(floor=[], persist=[], kw=[], wrms=[], urms=[], ugt={str(Nc): [] for Nc in a.Ncs}, uest={str(Nc): [] for Nc in a.Ncs}, tau=tau); rec['forced'] = bool(forcing)
        for i in range(ntraj):
            for j in starts:
                w0 = torch.tensor(np.ascontiguousarray(data[i, j])).to(dev)[None]; w1 = torch.tensor(np.ascontiguousarray(data[i, j+st])).to(dev)[None]
                eta = torch.tensor(np.ascontiguousarray(maps[i][j:j+st, :2])).to(dev); Xd = dns_map(eta, N); nuv = torch.full((1,), nu, device=dev)
                rec['floor'].append(float(rel_l2(pull(w0, Xd, nu, tau), w1))); rec['persist'].append(float(rel_l2(w0, w1)))
                kw0, z0, u0, g0, e0 = spectra(w0[0], a.Ncs); kw1, z1, u1, g1, e1 = spectra(w1[0], a.Ncs)
                for Nc in a.Ncs: rec['uest'][str(Nc)].append(e0[Nc])                           # from the start field only: what a user of the coarse solver could know
                rec['kw'].append(0.5*(kw0 + kw1)); rec['wrms'].append(0.5*(z0 + z1)); rec['urms'].append(0.5*(u0 + u1))
                for Nc in a.Ncs: rec['ugt'][str(Nc)].append(0.5*(g0[Nc] + g1[Nc]))
                G1 = grad(w1); n1 = float(torch.linalg.vector_norm(w1.double()))
                if a.extrap: nets['extrap'].wprev = torch.tensor(np.ascontiguousarray(data[i, j-st])).to(dev)[None]
                for k_, net in nets.items():
                    Xc = net.flow_map(net.velocities(w0, nuv), N).double(); pr = pull(w0, Xc, nu, tau) if k_ != 'operator' else net(w0, nuv)
                    rec[k_]['err'].append(float(rel_l2(pr, w1))); rec[k_]['delta'].append(float(((Xc - Xd)**2).sum(-1).mean().sqrt()))
                    rec[k_]['lin'].append(float(torch.linalg.vector_norm(((Xc - Xd)*G1).sum(-1)))/n1)         # first-order error: the displacement along the gradient of the field
        o['runs'][str(st)] = rec; json.dump(out, open(F, 'w'))
        m = lambda x: float(np.mean(x))
        print(f"{test} tau={tau:g} floor {m(rec['floor']):.4f} persist {m(rec['persist']):.3f} k_w {m(rec['kw']):.1f} | " +
              ' | '.join(f"{k_} {m(rec[k_]['err']):.4f} d={m(rec[k_]['delta']):.2e} lin={math.sqrt(m(rec['floor'])**2 + m(rec[k_]['lin'])**2):.4f}" for k_ in nets) + f' | {time.time()-t0:.0f}s', flush=True)
