"""Evaluation on held-out dense 64^4 trajectories. Every method supplies the stage densities of a long step of M small steps;
the long step itself (K = M kick-drift stages, one interpolation) is the same for all.
  oracle     true field history of the small-step reference (not a predictor: the floor set by one interpolation instead of M)
  frozen     stage-0 field held over the long step
  bigdt      (rollouts only) one Strang step of size M*dt
  ballistic  free streaming, linear  linear theory about the x-averaged state  (both: plane-wave contractions of f, no learning)
  coarseNc   dense kinetic solver on Nc^4 over the long step, started from the restricted f; coarseNci: its increments added to the exact stage 0;
             coarseNcl: linear theory from the fine state plus the nonlinear remainder of the coarse run (coarse run minus linear theory of the coarse state)
  L:<variant>:<stage>:s<seed>   learned operator
  remap      (rollouts only) the exact long step: fields recomputed every small step from f_n pulled back along the stages so far (M pull-backs, one interpolation)
part A: one long step from true states at several start times. part B: self-consistent rollouts to t = 24."""
import argparse, json, os, time, numpy as np, torch
from klearn_common import *
from klearn_model import *
p = argparse.ArgumentParser()
p.add_argument('--part', default='A'); p.add_argument('--Ms', default='5,10,20'); p.add_argument('--trajs', default='0-41'); p.add_argument('--variants', default='mom:sup,mom:e2e'); p.add_argument('--seeds', default='0,1,2')
p.add_argument('--tag', required=True); p.add_argument('--npts', type=int, default=1000000); p.add_argument('--starts', default='0,20,40,60,80,100'); p.add_argument('--coarse', default='16,24,32')
p.add_argument('--data', default='/root/tnop/data/klearn/test64'); p.add_argument('--skip', default=''); p.add_argument('--only', default=''); p.add_argument('--nid', type=int, default=24); p.add_argument('--save_remap', default='all'); p.add_argument('--load_remap', type=int, default=0); p.add_argument('--merge', default='', help='tag of an earlier run on the same samples whose methods are added before the summary')
a = p.parse_args(); dev = 'cuda'; R = '/root/tnop/results/klearn'; N = 64; S = 120; c64 = torch.complex64; c128 = torch.complex128
trajs = [i for i in ([int(x) for x in a.trajs.split(',')] if ',' in a.trajs else range(int(a.trajs.split('-')[0]), int(a.trajs.split('-')[-1])+1)) if os.path.exists(f'{a.data}/traj_{i:04d}.npz')]; Ms = [int(m) for m in a.Ms.split(',')]

def methods(M):
    meth = {'oracle': lambda s: s['true'], 'frozen': lambda s: s['ball'][:1].expand(M, -1), 'ballistic': lambda s: s['ball'][:M], 'linear': lambda s: linear_response(s['ball'], s['gbg'], M)}
    for Nc in [int(c) for c in a.coarse.split(',') if c]:
        meth[f'coarse{Nc}'] = lambda s, Nc=Nc: coarse_history(*restrict(s['f'], Nc), M); meth[f'coarse{Nc}i'] = lambda s, Nc=Nc: coarse_history(*restrict(s['f'], Nc), M, s['ball'][0].to(c128))
        def coarse_lin(s, Nc=Nc):       # linear theory from the fine readings + the nonlinear remainder seen by the coarse solver
            fc, ox, ov = restrict(s['f'], Nc); d = diagnostics(fc, J=M, ox=ox, ov=ov)
            return linear_response(s['ball'].to(c128), s['gbg'].to(c128), M) + coarse_history(fc, ox, ov, M) - linear_response(d['ball'], d['gbg'], M)
        meth[f'coarse{Nc}l'] = coarse_lin
    for vs in a.variants.split(','):
        if not vs: continue
        var, stg = vs.split(':')
        for sd in a.seeds.split(','):
            path = f'{R}/models/{var}_M{M}_s{sd}_{stg}.pt'
            if os.path.exists(path):
                m = load_model(path, dev); meth[f'L:{var}:{stg}:s{sd}'] = lambda s, m=m: m(s['mom'][None].to(c64), s['ball'][None].to(c64), s['gbg'][None].to(c64), s['hmom'][None].to(c64), s['hflag'][None])[0]
    skip = [x for x in a.skip.split(',') if x]; only = [x for x in a.only.split(',') if x]
    return {k: v for k, v in meth.items() if not any(k.startswith(x) for x in skip) and (not only or any(k.startswith(x) for x in only))}
def meta(i, Z): return dict(traj=i, kind=json.loads(str(Z['prm']))['kind'], ood=int(i >= a.nid), ee_max=float(Z['ee'].max()))
def summarise(names, vals, samples):
    """mean and median over samples, in and out of distribution; learned seeds also pooled as mean and std over seeds of the per-seed mean"""
    out = {}; ood = np.array([s['ood'] for s in samples]).astype(bool)
    for nm in names:
        out[nm] = {}
        for key, v in vals[nm].items():
            if key == 'sec': out[nm]['sec'] = float(np.mean(v)); continue
            v = np.array(v, float)
            for grp, sel in (('id', ~ood), ('ood', ood), ('all', ood | ~ood)):
                if sel.any(): out[nm].setdefault(grp, {})[key] = dict(mean=float(v[sel].mean()), median=float(np.median(v[sel])), p90=float(np.percentile(v[sel], 90)))
    pooled = {}
    for nm in names:
        if nm.startswith('L:'): pooled.setdefault(nm.rsplit(':', 1)[0], []).append(nm)
    for g, mem in pooled.items():
        out[g] = {'seeds': len(mem)}
        for grp in ('id', 'ood', 'all'):
            if grp not in out[mem[0]]: continue
            out[g][grp] = {key: dict(mean=float(np.mean([out[m][grp][key]['mean'] for m in mem])), std=float(np.std([out[m][grp][key]['mean'] for m in mem])),
                                     median=float(np.mean([out[m][grp][key]['median'] for m in mem]))) for key in out[mem[0]][grp]}
    return out

res = dict(args=vars(a), trajs=trajs); gen = torch.Generator(device='cpu').manual_seed(0); t00 = time.time()
with torch.no_grad():
    if a.part == 'A':
        idx = torch.randint(0, N, (a.npts, 4), generator=gen).to(dev); P = phys(idx, N)[None]; flat = (((idx[:, 0]*N + idx[:, 1])*N + idx[:, 2])*N + idx[:, 3])
        starts = [int(s) for s in a.starts.split(',')]
        for M in Ms:
            meth = methods(M); vals = {k: dict(field=[], f_or=[], f_ref=[], sec=[]) for k in meth}; samples = []
            for i in trajs:
                Z = np.load(f'{a.data}/traj_{i:04d}.npz'); fs = np.load(f'{a.data}/traj_{i:04d}_f.npy', mmap_mode='r'); fe = int(Z['fevery']); g = lambda k: torch.tensor(Z[k]).to(dev)
                rho, mom, ball, gbg = g('rho'), g('mom'), g('ball'), g('gbg')
                for n in starts:
                    if n + M > S: continue
                    f = torch.tensor(np.asarray(fs[n//fe]).astype(np.float32)).to(dev); fref = torch.tensor(np.asarray(fs[(n+M)//fe]).astype(np.float32)).to(dev).reshape(-1)[flat]
                    s = dict(mom=mom[n], ball=ball[n], gbg=gbg[n], hmom=mom[max(n-M, 0)], hflag=torch.tensor(float(n >= M), device=dev), f=f, true=rho[n:n+M])
                    f_or = interp4(f[None], long_back(P, field_grid(rho[n:n+M])[None]))[0]; no, nr = torch.linalg.vector_norm(f_or), torch.linalg.vector_norm(fref)
                    samples.append(dict(n=n, amp=float(torch.sqrt((mom[n, 0].abs()**2).sum() - mom[n, 0, NM//2].abs()**2)), ee=float(Z['ee'][n]), **meta(i, Z)))
                    for nm, fn in meth.items():
                        torch.cuda.synchronize(); t0 = time.time(); r = fn(s).to(c128); torch.cuda.synchronize(); vals[nm]['sec'].append(time.time()-t0)
                        fp = interp4(f[None], long_back(P, field_grid(r)[None]))[0]; vals[nm]['field'].append(float(field_err2(r[None], rho[None, n:n+M]).sqrt()))
                        vals[nm]['f_or'].append(float(torch.linalg.vector_norm(fp-f_or)/no)); vals[nm]['f_ref'].append(float(torch.linalg.vector_norm(fp-fref)/nr))
                print(f'M={M} traj {i} done, {time.time()-t00:.0f}s', flush=True)
            for mt in [x for x in a.merge.split(',') if x]:
                o = json.load(open(f'{R}/evalA_{mt}.json'))[f'M{M}']; assert [(q['traj'], q['n']) for q in o['samples']] == [(q['traj'], q['n']) for q in samples]
                for k, v in o['methods'].items(): vals.setdefault(k, v)
            res[f'M{M}'] = dict(samples=samples, methods=vals, summary=summarise(list(vals), vals, samples)); json.dump(res, open(f'{R}/evalA_{a.tag}.json', 'w'))
            for nm, sm in res[f'M{M}']['summary'].items():
                if 'id' in sm: print(M, nm, 'ID field %.4f f_or %.5f f_ref %.5f' % tuple(sm['id'][k]['mean'] for k in ('field', 'f_or', 'f_ref')), ('OOD field %.4f f_or %.5f' % tuple(sm['ood'][k]['mean'] for k in ('field', 'f_or'))) if 'ood' in sm else '', flush=True)
    else:
        os.makedirs(f'{R}/remap', exist_ok=True); keep = trajs if a.save_remap == 'all' else [int(x) for x in a.save_remap.split(',') if x]; nrm = lambda x: float(torch.linalg.vector_norm(x))
        def rollout(nm, fn, M, prm, rho, fs, fe, rm=None):
            """self-consistent rollout with long steps; returns stage densities used (S,NM), f at the 20-step marks, errors against the reference (and the remapped run)"""
            f = f0_dense(prm, N, dev); l0 = nrm(f); hmom = torch.zeros(6, NM, dtype=c128, device=dev); hflag = torch.tensor(0.0, device=dev); hist = []; fer = []; frm = []; snaps = []; torch.cuda.synchronize(); t0 = time.time()
            for n in range(0, S, M):
                if nm == 'bigdt':
                    r = diagnostics(f, J=1, dt=M*DT)['ball'][0]; f = pullback_dense(f, field_grid(r[None]), dt=M*DT); r = r[None].expand(M, -1)
                elif nm == 'remap':          # fields recomputed at every small step from f_n pulled back along the stages so far: the exact long step, no extra interpolation
                    r = [diagnostics(f, J=1)['ball'][0]]
                    for j in range(1, M): r.append(diagnostics(pullback_dense(f, field_grid(torch.stack(r))), J=1)['ball'][0])
                    r = torch.stack(r); f = pullback_dense(f, field_grid(r))
                else:
                    d = diagnostics(f); s = dict(mom=d['mom'], ball=d['ball'], gbg=d['gbg'], hmom=hmom, hflag=hflag, f=f, true=rho[n:n+M]); r = fn(s).to(c128)
                    f = pullback_dense(f, field_grid(r)); hmom = d['mom']; hflag = torch.tensor(1.0, device=dev)
                hist.append(r)
                if (n + M) % 20 == 0:
                    ref = torch.tensor(np.asarray(fs[(n+M)//fe]).astype(np.float32)).to(dev); fer.append(nrm(f-ref)/nrm(ref)); del ref
                    if rm is not None: frm.append(nrm(f-rm[len(fer)-1].float())/nrm(rm[len(fer)-1].float()))
                    if nm == 'remap': snaps.append(f.half())
            torch.cuda.synchronize(); return torch.cat(hist), snaps, fer, frm, time.time()-t0, nrm(f)/l0
        for M in Ms:
            # an earlier pass without learning (tag base0M<M>, same trajectories) is reused: its 'remap' snapshots are read from disk and its methods are merged in
            basef = f'{R}/evalB_base0M{M}.json'; obase = None
            while os.path.exists(basef) and a.tag != f'base0M{M}':
                try:
                    obase = json.load(open(basef))[f'M{M}']
                    if [q['traj'] for q in obase['samples']] == trajs: break
                except Exception: pass
                obase = None; time.sleep(30)
            load_rm = bool(a.load_remap or obase); merge = [x for x in a.merge.split(',') if x] + ([f'base0M{M}'] if obase else [])
            only = [x for x in a.only.split(',') if x]; meth = {'remap': None, **methods(M), 'bigdt': None}
            meth = {k: v for k, v in meth.items() if not any(k.startswith(x) for x in a.skip.split(',') if x) and (not only or any(k.startswith(x) for x in only)) and not (load_rm and k == 'remap') and not (obase and k in obase['methods'])}
            vals = {k: dict(field=[], field_rm=[], f_end=[], f_end_rm=[], ee_err=[], l2=[], sec=[]) for k in meth}; curves = {k: [] for k in meth}; ferr_t = {k: [] for k in meth}; ferr_rm_t = {k: [] for k in meth}; samples = []
            for i in trajs:
                Z = np.load(f'{a.data}/traj_{i:04d}.npz'); fs = np.load(f'{a.data}/traj_{i:04d}_f.npy', mmap_mode='r'); fe = int(Z['fevery']); prm = json.loads(str(Z['prm']))
                rho = torch.tensor(Z['rho']).to(dev); samples.append(dict(ee_ref=[float(x) for x in Z['ee'][:S]], l2_ref=float(Z['l2'][S]/Z['l2'][0]), **meta(i, Z))); ee_ref = torch.tensor(Z['ee'][:S]).to(dev); rm = None; hrm = None
                if load_rm: rm = [torch.tensor(np.load(f'{R}/remap/t{i}_M{M}_s{20*(q+1)}.npy')).to(dev) for q in range(S//20)]; hrm = torch.tensor(np.load(f'{R}/remap/t{i}_M{M}_rho.npy')).to(dev)
                for nm, fn in meth.items():
                    hist, snaps, fer, frm, sec, l2 = rollout(nm, fn, M, prm, rho, fs, fe, rm); ee = e_energy(hist)
                    if nm == 'remap':
                        rm = snaps; hrm = hist; frm = [0.0]*len(fer)
                        if i in keep:
                            for q, sn in enumerate(snaps): np.save(f'{R}/remap/t{i}_M{M}_s{20*(q+1)}.npy', sn.cpu().numpy())
                            np.save(f'{R}/remap/t{i}_M{M}_rho.npy', hist.cpu().numpy())
                    v = vals[nm]; v['sec'].append(sec); v['field'].append(float(field_err2(hist[None], rho[None, :S]).sqrt())); v['field_rm'].append(float(field_err2(hist[None], hrm[None]).sqrt()) if hrm is not None else float('nan'))
                    v['f_end'].append(fer[-1]); v['f_end_rm'].append(frm[-1] if frm else float('nan')); v['l2'].append(l2); v['ee_err'].append(float(((ee.log() - ee_ref.log()).abs()).mean()))
                    curves[nm].append([float(x) for x in ee.float()]); ferr_t[nm].append(fer); ferr_rm_t[nm].append(frm)
                print(f'M={M} traj {i} done, {time.time()-t00:.0f}s', flush=True)
                res[f'M{M}'] = dict(samples=samples, methods=vals, curves=curves, ferr_t=ferr_t, ferr_rm_t=ferr_rm_t, summary=summarise(list(meth), vals, samples)); json.dump(res, open(f'{R}/evalB_{a.tag}.json', 'w'))
            for mt in merge:
                o = json.load(open(f'{R}/evalB_{mt}.json'))[f'M{M}']; assert [q['traj'] for q in o['samples']] == [q['traj'] for q in samples]; r_ = res[f'M{M}']
                for key in ('methods', 'curves', 'ferr_t', 'ferr_rm_t'):
                    for k, v in o[key].items(): r_[key].setdefault(k, v)
            if merge:
                r_ = res[f'M{M}']; r_['summary'] = summarise(list(r_['methods']), r_['methods'], samples); json.dump(res, open(f'{R}/evalB_{a.tag}.json', 'w'))
            for nm, sm in res[f'M{M}']['summary'].items():
                if 'id' in sm: print(M, nm, 'ID field %.4f field_rm %.4f f_end %.4f f_end_rm %.4f l2 %.4f' % tuple(sm['id'][k]['mean'] for k in ('field', 'field_rm', 'f_end', 'f_end_rm', 'l2')), ('OOD field %.4f field_rm %.4f f_end %.4f f_end_rm %.4f' % tuple(sm['ood'][k]['mean'] for k in ('field', 'field_rm', 'f_end', 'f_end_rm'))) if 'ood' in sm else '', flush=True)
