"""Dense 2D2V Vlasov-Poisson trajectories for a family of initial conditions (two-stream, Landau, bump-on-tail and
out-of-distribution variants). Small steps dt = 0.2 up to t = 24. Saved for every small step: the stage density modes
(the field history), the moment modes and the moments on the spatial grid, the free-drift and background readings used
by the linear-theory baseline. f is saved every `fevery` steps (full grid or subsampled).
  split train: seeds 0.. ; kinds cycle ts,ts,landau,bump          -> data/klearn/train<N>/
  split test : first 24 in distribution (index 0 = the canonical two-stream of vlasov4d.py), then 18 out of distribution"""
import argparse, json, os, time, numpy as np, torch
from klearn_common import *
p = argparse.ArgumentParser()
p.add_argument('--split', default='train'); p.add_argument('--N', type=int, default=64); p.add_argument('--i0', type=int, default=0); p.add_argument('--n', type=int, default=200)
p.add_argument('--steps', type=int, default=120); p.add_argument('--fevery', type=int, default=10); p.add_argument('--fsub', type=int, default=2); p.add_argument('--out', default=None)
p.add_argument('--canon', type=int, default=0, help='run only the canonical case (check against vlasov_dense_N64.json)')
a = p.parse_args(); dev = 'cuda'; N = a.N; out = a.out or f'/root/tnop/data/klearn/{a.split}{N}'; os.makedirs(out, exist_ok=True)
TRAIN_KINDS = ['ts', 'ts', 'landau', 'bump']
TEST_KINDS = ['ts']*12 + ['landau']*6 + ['bump']*6 + ['ts_fast']*3 + ['ts_cold']*3 + ['ts_strong']*3 + ['ts_m3']*3 + ['ts_asym']*3 + ['landau_strong']*3

def params(split, i):
    if split == 'train': return sample_ic(TRAIN_KINDS[i % 4], np.random.default_rng([11, i]))
    if i == 0: return CANON
    return sample_ic(TEST_KINDS[i], np.random.default_rng([23, i]))

@torch.no_grad()
def run(prm, tag):
    f = f0_dense(prm, N, dev); rec = dict(rho=[], mom=[], ball=[], gbg=[], momgrid=[], l2=[]); snaps = []; t0 = time.time()
    dv = 2*vmax/N; vv = -vmax + torch.arange(N, device=dev).float()*dv
    for n in range(a.steps+1):
        d = diagnostics(f); rec['rho'].append(d['ball'][0].cpu().numpy()); rec['mom'].append(d['mom'].cpu().numpy().astype(np.complex64))
        rec['ball'].append(d['ball'].cpu().numpy().astype(np.complex64)); rec['gbg'].append(d['gbg'].cpu().numpy().astype(np.complex64)); rec['l2'].append(float(torch.linalg.vector_norm(f)))
        A0 = f.sum(3); A1 = f @ vv; A2 = f @ (vv*vv)
        rec['momgrid'].append((torch.stack([A0.sum(2), A0 @ vv, A1.sum(2), A0 @ (vv*vv), A1 @ vv, A2.sum(2)])*dv*dv).cpu().numpy())
        if n % a.fevery == 0: snaps.append(f[::a.fsub, ::a.fsub, ::a.fsub, ::a.fsub].cpu().numpy().astype(np.float16))
        if n == a.steps: break
        f = pullback_dense(f, field_grid(d['ball'][:1]))
    rho = np.stack(rec['rho']); ee = e_energy(torch.tensor(rho)).numpy()
    np.save(f'{out}/{tag}_f.npy', np.stack(snaps)); np.save(f'{out}/{tag}_momgrid.npy', np.stack(rec['momgrid']).astype(np.float32))
    np.savez(f'{out}/{tag}.npz', prm=json.dumps(prm), N=N, dt=DT, fevery=a.fevery, fsub=a.fsub, rho=rho, mom=np.stack(rec['mom']), ball=np.stack(rec['ball']), gbg=np.stack(rec['gbg']),
             ee=ee, l2=np.array(rec['l2']), mass=rho[:, NM//2].real)
    return ee, time.time()-t0

if a.canon:
    ee, sec = run(CANON, 'canon_check'); ref = json.load(open('/root/tnop/results/vlasov_dense_N64.json'))['steps']
    r = np.array([s['electric_energy'] for s in ref])[:len(ee)]; print('max relative difference of the electric energy against vlasov4d.py:', float(np.abs(ee[:len(r)]/r - 1).max()), f'{sec:.0f}s'); raise SystemExit
for i in range(a.i0, a.i0 + a.n):
    tag = f'traj_{i:04d}'
    if os.path.exists(f'{out}/{tag}.npz'): continue
    if a.split == 'test' and i >= len(TEST_KINDS): break
    prm = params(a.split, i); ee, sec = run(prm, tag)
    print(json.dumps(dict(i=i, kind=prm['kind'], ee0=float(ee[0]), ee_max=float(ee.max()), ee_end=float(ee[-1]), sec=round(sec, 1))), flush=True)
