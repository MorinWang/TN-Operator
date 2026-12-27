"""Tensor-train 2D2V Vlasov-Poisson with LONG steps. The state is a quantics tensor train (pieces copied from vlasov4d.py: cross
interpolation with oversampled rows, tt_cross_os + tt_round). One long step = M small steps = ONE pull-back along the composition of
M kick-drift stages. The stage fields come from a predictor that only reads cheap contractions of the train:
  small      M = 1, the classical scheme (one pull-back per small step)
  frozen     stage-0 field held over the long step
  linear     linear theory about the x-averaged state (plane-wave contractions)
  coarse<Nc>[i|l]  dense kinetic solver on the block-averaged Nc^4 grid (Nc = 16, 32) over the long step ('i': increments on the exact stage 0;
             'l': linear theory of the fine state plus the nonlinear remainder of the coarse run)
  learned    neural operator reading the moment modes (klearn_model.py)
  oracle     field history of the dense small-step reference (not a predictor)
--selftest checks the contractions against a dense array. --compare A,B measures the difference between two saved runs."""
import argparse, json, math, os, time, numpy as np, torch
from qtt import tt_cross, tt_cross_os, tt_round, tt_eval, tt_params, tt_bonds
from qttd import digits_from_idx, idx_from_digits, tt_svd_d, tt_dense_d, tt_planewave, from_sites
from klearn_common import *
from klearn_model import *
p = argparse.ArgumentParser()
p.add_argument('--N', type=int, default=64); p.add_argument('--traj', type=int, default=0); p.add_argument('--M', type=int, default=1); p.add_argument('--method', default='small'); p.add_argument('--ckpt', default='')
p.add_argument('--rank', type=int, default=64); p.add_argument('--chi', type=int, default=64); p.add_argument('--eps', type=float, default=1e-3); p.add_argument('--sweeps', type=int, default=1)
p.add_argument('--steps', type=int, default=120); p.add_argument('--tag', default=''); p.add_argument('--save_every', type=int, default=20); p.add_argument('--selftest', type=int, default=0); p.add_argument('--compare', default='')
p.add_argument('--data', default='/root/tnop/data/klearn/test64'); p.add_argument('--post', default=''); p.add_argument('--onestep', default='')
a = p.parse_args(); dev = 'cuda'; R = '/root/tnop/results/klearn'; os.makedirs(f'{R}/tt', exist_ok=True); D = 4; cd = torch.complex128

def tt_readings(cores, J):
    """free-drift density modes ball (J,NM) and background characteristic function gbg (J,NM): plane-wave contractions"""
    L = len(cores); N = 2**L; hx = Lx/N; dv = 2*vmax/N; mx, my = mode_table(dev); kx, ky = (k0*mx).double(), (k0*my).double(); c = dv*dv/N**2
    tau = (torch.arange(J, device=dev).double() + 0.5)*DT; u = torch.arange(J, device=dev).double()*DT; e = lambda z: z[None].expand(J, -1)
    ph = torch.stack([e(kx)*hx, e(ky)*hx, kx[None]*tau[:, None]*dv, ky[None]*tau[:, None]*dv], -1).reshape(-1, 4)
    ball = tt_planewave(cores, ph).reshape(J, NM)*torch.exp(1j*(kx + ky)[None]*tau[:, None]*vmax)*c
    ph = torch.stack([e(kx)*0, e(ky)*0, kx[None]*u[:, None]*dv, ky[None]*u[:, None]*dv], -1).reshape(-1, 4)
    gbg = tt_planewave(cores, ph).reshape(J, NM)*torch.exp(1j*(kx + ky)[None]*u[:, None]*vmax)*c
    return ball, gbg

def tt_moments(cores):
    """modes of n, Jx, Jy, Pxx, Pxy, Pyy (6,NM): plane waves in x times polynomial weights in v, carried as a 6-vector along the train"""
    L = len(cores); N = 2**L; hx = Lx/N; dv = 2*vmax/N; mx, my = mode_table(dev); kx, ky = (k0*mx).double(), (k0*my).double()
    bits = torch.stack([((torch.arange(16, device=dev) >> (3-q)) & 1) for q in range(4)], 1).double(); v = torch.zeros(NM, 1, 6, dtype=cd, device=dev); v[:, 0, 0] = 1
    for k, c in enumerate(cores):
        sc = 2.0**(L-1-k); al, be = dv*sc*bits[:, 2], dv*sc*bits[:, 3]; T = torch.zeros(16, 6, 6, dtype=torch.float64, device=dev)
        T[:, 0, 0] = 1; T[:, 0, 1] = al; T[:, 0, 2] = be; T[:, 0, 3] = al*al; T[:, 0, 4] = al*be; T[:, 0, 5] = be*be
        T[:, 1, 1] = 1; T[:, 1, 3] = 2*al; T[:, 1, 4] = be; T[:, 2, 2] = 1; T[:, 2, 4] = al; T[:, 2, 5] = 2*be; T[:, 3, 3] = 1; T[:, 4, 4] = 1; T[:, 5, 5] = 1
        ph = torch.exp(-1j*sc*hx*(kx[:, None]*bits[:, 0] + ky[:, None]*bits[:, 1]))
        v = torch.einsum('mrsb,rsq->mqb', torch.einsum('mra,msab->mrsb', v, ph[:, :, None, None]*T[None].to(cd)), c.to(cd))
    r = v[:, 0, :].T*(dv*dv/N**2); n = r[0]; V = vmax
    return torch.stack([n, r[1] - V*n, r[2] - V*n, r[3] - 2*V*r[1] + V*V*n, r[4] - V*r[1] - V*r[2] + V*V*n, r[5] - 2*V*r[2] + V*V*n])

def tt_block_mean(cores, m):
    """block means on the (2^m)^4 grid as a dense array, and the offsets of its nodes (same convention as klearn_common.restrict)"""
    L = len(cores); N = 2**L; r = 2**(L-m)
    if m == L: return tt_dense_d(cores, D).float(), 0.0, 0.0
    v = torch.ones(1, dtype=cores[0].dtype, device=dev)
    for c in reversed(cores[m:]): v = c.mean(1) @ v
    last = torch.einsum('asb,b->as', cores[m-1], v); T = cores[0].reshape(16, -1)          # the fine sites are contracted first, so no (16^m, chi) array is formed
    for c in cores[1:m-1]: T = (T @ c.reshape(c.shape[0], -1)).reshape(-1, c.shape[2])
    return from_sites((T @ last).reshape([16]*m), D).float(), 0.5*(r-1)*Lx/N, 0.5*(r-1)*2*vmax/N

def tt_points(cores, idx):
    L = len(cores); return tt_eval(cores, digits_from_idx(idx, L), chunk=max(1024, int(1e8/max(max(tt_bonds(cores)), 8)**2)))

if a.selftest:
    with torch.no_grad():
        N = 32; f = f0_dense(CANON, N, dev); Eg = field_grid(diagnostics(f)['ball'][:1])
        for _ in range(3): f = pullback_dense(f, Eg*20)
        cores, e = tt_svd_d(f.double(), eps=1e-10); d = diagnostics(f, J=6); ball, gbg = tt_readings(cores, 6); mom = tt_moments(cores)
        mk = ((mode_table(dev)[0].abs() < N/2) & (mode_table(dev)[1].abs() < N/2))
        print('tt-svd error', e, 'bonds', tt_bonds(cores)); print('ball', float((ball*mk - d['ball']).abs().max()), 'gbg', float(((gbg - d['gbg'])*mk).abs().max()), 'mom', float(((mom - d['mom'])*mk).abs().max()), 'scale', float(d['mom'].abs().max()))
        fc, ox, ov = tt_block_mean(cores, 4); fd, ox2, ov2 = restrict(f, 16); print('block mean', float((fc - fd).abs().max()), ox - ox2, ov - ov2)
        r1 = coarse_history(fd, ox2, ov2, 3); r0 = torch.stack([diagnostics(f, J=1)['ball'][0]]); print('coarse stage 0 against fine stage 0 (relative field error)', float(field_err2(r1[None, :1], r0[None]).sqrt()))
        lin = linear_response(d['ball'], d['gbg'], 6); print('linear', lin.shape)
    raise SystemExit
if a.compare:
    A, B = a.compare.split(','); out = {}; g = torch.Generator(device='cpu').manual_seed(0)
    with torch.no_grad():
        for n in range(0, a.steps+1, a.save_every):
            fa, fb = f'{R}/tt/{A}_s{n}.pt', f'{R}/tt/{B}_s{n}.pt'
            if not (os.path.exists(fa) and os.path.exists(fb)): continue
            ca = [c.to(dev) for c in torch.load(fa)]; cb = [c.to(dev) for c in torch.load(fb)]; N = 2**len(ca); idx = torch.randint(0, N, (2**20, 4), generator=g).to(dev)
            va, vb = tt_points(ca, idx), tt_points(cb, idx); out[n] = dict(rel_diff=float(torch.linalg.vector_norm(va-vb)/torch.linalg.vector_norm(vb)))
            print(n, out[n], flush=True)
        ra, rb = [torch.tensor(np.load(f'{R}/tt/{x}_rho.npy')).to(dev) for x in (A, B)]; S_ = min(len(ra), len(rb)); out['field_rel_diff'] = float(field_err2(ra[None, :S_], rb[None, :S_]).sqrt())
        out['field_rel_diff_windows'] = [float(field_err2(ra[None, q:q+20], rb[None, q:q+20]).sqrt()) for q in range(0, S_, 20)]; print(out['field_rel_diff'], out['field_rel_diff_windows'])
    json.dump(out, open(f'{R}/ttcmp_{A}__{B}.json', 'w')); raise SystemExit

if a.onestep:
    # One long step from the saved states of a small-step tensor-train run (tag <onestep>, any grid): every predictor reads the saved train and is
    # compared with the field history that the small-step run itself produced over the next M small steps. Tests the transfer of the operator
    # (trained on 64^4 dense data) to other resolutions without the sensitivity of long rollouts.
    rho = torch.tensor(np.load(f'{R}/tt/{a.onestep}_rho.npy')).to(dev); out = {}; c64 = torch.complex64
    with torch.no_grad():
        for M in (5, 10, 20):
            models = {f'L:{v}': load_model(f'{R}/models/{v}_M{M}_s0_e2e.pt', dev) for v in ('lin', 'mom') if os.path.exists(f'{R}/models/{v}_M{M}_s0_e2e.pt')}; res = {}
            for n in range(0, a.steps - M + 1, a.save_every):
                fa = f'{R}/tt/{a.onestep}_s{n}.pt'
                if not os.path.exists(fa): continue
                cores = [c.to(dev).double() for c in torch.load(fa)]; L_ = len(cores); ball, gbg = tt_readings(cores, M); mom = tt_moments(cores); true = rho[n:n+M]; pr = {}
                pr['frozen'] = ball[:1].expand(M, -1); pr['linear'] = linear_response(ball, gbg, M)
                for Nc in (16, 32):
                    fc, ox, ov = tt_block_mean(cores, int(math.log2(Nc))); pr[f'coarse{Nc}i'] = coarse_history(fc, ox, ov, M, ball[0])
                for k, m in models.items(): pr[k] = m(mom[None].to(c64), ball[None].to(c64), gbg[None].to(c64), torch.zeros(1, 6, NM, dtype=c64, device=dev), torch.zeros(1, device=dev))[0].to(cd)
                for k, r in pr.items(): res.setdefault(k, []).append(float(field_err2(r[None], true[None]).sqrt()))
            out[f'M{M}'] = dict(per_state=res, mean={k: float(np.mean(v)) for k, v in res.items()}); print(M, {k: round(v, 4) for k, v in out[f'M{M}']['mean'].items()}, flush=True)
    json.dump(out, open(f'{R}/ttone_{a.onestep}.json', 'w')); raise SystemExit
if a.post:
    # errors of the saved states of run <post> against the dense small-step reference and against the dense exact long step (remap) of the same trajectory
    out = {}; fref = np.load(f'{a.data}/traj_{a.traj:04d}_f.npy', mmap_mode='r'); nrm = torch.linalg.vector_norm
    with torch.no_grad():
        for n in range(0, a.steps+1, a.save_every):
            fa = f'{R}/tt/{a.post}_s{n}.pt'
            if not os.path.exists(fa): continue
            m64 = tt_block_mean([c.to(dev).double() for c in torch.load(fa)], 6)[0]; ref = torch.tensor(np.asarray(fref[n//5]).astype(np.float32)).to(dev); out[n] = dict(err_ref=float(nrm(m64-ref)/nrm(ref)))
            for Mq in (5, 10, 20):
                fr = f'{R}/remap/t{a.traj}_M{Mq}_s{n}.npy'
                if os.path.exists(fr): rm = torch.tensor(np.load(fr).astype(np.float32)).to(dev); out[n][f'err_remap_M{Mq}'] = float(nrm(m64-rm)/nrm(rm))
            print(n, out[n], flush=True)
    json.dump(out, open(f'{R}/ttpost_{a.post}.json', 'w')); raise SystemExit
N = a.N; L = int(math.log2(N)); M = a.M; hx = Lx/N; dv = 2*vmax/N; Z = np.load(f'{a.data}/traj_{a.traj:04d}.npz'); prm = json.loads(str(Z['prm'])); rho_ref = torch.tensor(Z['rho']).to(dev); fe = int(Z['fevery'])
fref = np.load(f'{a.data}/traj_{a.traj:04d}_f.npy', mmap_mode='r'); model = load_model(f'{R}/models/{a.ckpt}.pt', dev) if a.method == 'learned' else None; tag = a.tag or f'N{N}_t{a.traj}_{a.method}_M{M}_c{a.chi}'
if a.method == 'small': assert M == 1
J = M if a.method == 'linear' or a.method.endswith('l') or (a.method == 'learned' and model.feats == 'lin') else 1
log = dict(args=vars(a), N=N, grid_points=float(N)**4, prm=prm, steps=[], ee_ref=[float(x) for x in Z['ee']]); Jc = None; hmom = torch.zeros(6, NM, dtype=cd, device=dev); hflag = torch.tensor(0.0, device=dev); used = []
def sync(): torch.cuda.synchronize(); return time.time()
with torch.no_grad():
    t0 = time.time(); cores, Jc, nev = tt_cross(lambda dg: f0_eval(phys(idx_from_digits(dg, D), N), prm), L, [a.rank]*(L-1), sweeps=2, dev=dev, d=16); cores = tt_round(cores, a.chi, a.eps)
    print(f'initial condition: {nev} evaluations = {nev/float(N)**4:.2e} of the grid, bonds {tt_bonds(cores)}, {time.time()-t0:.0f}s', flush=True)
    for n in range(0, a.steps+1, M):
        # ---- readings (cheap contractions) and the stage fields of the next long step
        t0 = sync(); ball, gbg = tt_readings(cores, J); tr = sync() - t0; rec = dict(step=n, t=n*DT, ee_exact=float(e_energy(ball[0])), mass=float(ball[0, NM//2].real), params=tt_params(cores), chi=max(tt_bonds(cores)))
        if n % a.save_every == 0:
            torch.save([c.float().cpu() for c in cores], f'{R}/tt/{tag}_s{n}.pt')
            ar = torch.arange(min(N, 256), device=dev)*(N//min(N, 256)); XI, VI = torch.meshgrid(ar, ar, indexing='ij')
            sl = tt_points([c.float() for c in cores], torch.stack([XI.reshape(-1), torch.zeros_like(XI.reshape(-1)), VI.reshape(-1), torch.full_like(XI.reshape(-1), N//2)], 1)); np.save(f'{R}/tt/{tag}_s{n}_xvx.npy', sl.reshape(len(ar), len(ar)).cpu().numpy().astype(np.float16))
            m64, _, _ = tt_block_mean(cores, 6); ref = torch.tensor(np.asarray(fref[n//fe]).astype(np.float32)).to(dev); rec['err_vs_dense64'] = float(torch.linalg.vector_norm(m64-ref)/torch.linalg.vector_norm(ref)); del m64, ref
        if n >= a.steps:
            log['steps'].append(rec); print(json.dumps(rec), flush=True); break
        t0 = sync()
        if a.method == 'learned': mom = tt_moments(cores)
        t1 = sync()
        if a.method in ('small', 'frozen'): r = ball[:1].expand(M, -1)
        elif a.method == 'oracle': r = rho_ref[n:n+M]
        elif a.method == 'linear': r = linear_response(ball, gbg, M)
        elif a.method.startswith('coarse'):
            Nc = int(a.method.strip('coarseil')); fc, ox, ov = tt_block_mean(cores, int(math.log2(Nc))); r = coarse_history(fc, ox, ov, M, ball[0] if a.method.endswith('i') else None)
            if a.method.endswith('l'): dc = diagnostics(fc, J=M, ox=ox, ov=ov); r = linear_response(ball, gbg, M) + r - linear_response(dc['ball'], dc['gbg'], M)
        elif a.method == 'learned':
            c64 = torch.complex64; r = model(mom[None].to(c64), ball[None].to(c64), gbg[None].to(c64), hmom[None].to(c64), hflag[None])[0].to(cd); hmom = mom; hflag = torch.tensor(1.0, device=dev)
        t2 = sync(); Egs = field_grid(r); used.append(r); rec.update(sec_read=tr+t1-t0, sec_pred=t2-t1, ee_stage=[float(x) for x in e_energy(r)])
        # ---- one pull-back along the composition of the M stages
        torch.cuda.reset_peak_memory_stats(); c32 = [c.float() for c in cores]; ch = max(1024, int(1e8/max(max(tt_bonds(cores)), 8)**2)); rk = [min(a.rank, b_ + 8) for b_ in tt_bonds(cores)]
        def fun(dg):
            res = []
            for b0 in range(0, dg.shape[0], 65536):
                idx, w = corners(long_back(phys(idx_from_digits(dg[b0:b0+65536], D), N)[None], Egs[None])[0], N)
                res.append((tt_eval(c32, digits_from_idx(idx.reshape(-1, 4), L), chunk=ch).reshape(-1, 16)*w).sum(1).double())
            return torch.cat(res)
        cores, Jc, nev = tt_cross_os(fun, L, rk, J=Jc, sweeps=a.sweeps, dev=dev, d=16); cores = tt_round(cores, a.chi, a.eps)
        mass = float(tt_planewave(cores, torch.zeros(1, 4, device=dev)).real)*dv*dv/N**2; cores[0] = cores[0]/mass
        t3 = sync(); rec.update(sec_pull=t3-t2, evals=nev, peak_GB=torch.cuda.max_memory_allocated()/2**30); log['steps'].append(rec)
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items() if k != 'ee_stage'}), flush=True)
        used_t = torch.cat(used); log['field_err_vs_dense64'] = float(field_err2(used_t[None], rho_ref[None, :used_t.shape[0]]).sqrt())
        log['wall'] = dict(read=sum(s.get('sec_read', 0) for s in log['steps']), pred=sum(s.get('sec_pred', 0) for s in log['steps']), pull=sum(s.get('sec_pull', 0) for s in log['steps']), pullbacks=len(used))
        json.dump(log, open(f'{R}/tt_{tag}.json', 'w'))
    np.save(f'{R}/tt/{tag}_rho.npy', torch.cat(used).cpu().numpy())
json.dump(log, open(f'{R}/tt_{tag}.json', 'w'))
