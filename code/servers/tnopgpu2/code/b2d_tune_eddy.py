"""Classical closure baseline: fits the two numbers (c, p) of the spectral eddy damping of CoarseSolverEddy for every
coarse grid, by a grid search on training trajectories (never on test data).
decay: first trajectories of N256_train, N512_train, N1024_train together (one pair of numbers for all Reynolds numbers,
       like the operator trained on mixed Reynolds numbers); kolmo: N256_train of the forced flow.
Criterion: mean one-step relative L2 error (averaged over the sets). Result: results/b2d/eddy_tune.json
usage: python b2d_tune_eddy.py"""
import json, os, numpy as np, torch
torch.set_num_threads(1)
from common import load_frames, rel_l2
from b2d_models import CoarseSolverEddy, CoarseSolverEddyF
dev = 'cuda'; R = '/root/tnop/results/b2d'; F = f'{R}/eddy_tune.json'; out = json.load(open(F)) if os.path.exists(F) else {}
CS = [0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]; PS = [1, 2, 4]
JOBS = dict(decay=(['/root/tnop/data/decay/N256_train', '/root/tnop/data/decay/N512_train', '/root/tnop/data/decay/N1024_train'], 2, [16, 32, 64, 128]),
            kolmo=(['/root/tnop/data/kolmo/N256_train'], 1, [32, 64, 128]), kolmo_f=(['/root/tnop/data/kolmo/N256_train'], 1, [32, 64, 128]))   # kolmo_f: forcing integrated along the path
with torch.no_grad():
    for part, (dirs, stride, Ncs) in JOBS.items():
        sets = []
        for d in dirs:
            m = json.load(open(f'{d}/meta.json')); x = torch.tensor(load_frames(d, stride, 4)); T = x.shape[1]; js = list(range(0, T-1, max(1, (T-1)//6)))[:6]
            sets.append((m, x[:, js].reshape(-1, *x.shape[2:]), x[:, [j+1 for j in js]].reshape(-1, *x.shape[2:])))
        for Nc in Ncs:
            if f'{part}/{Nc}' in out: continue
            tab = {}
            for p in PS:
                for c in CS:
                    if c == 0 and p > 1: tab[f'{p}/{c}'] = tab[f'1/{c}']; continue
                    errs = []
                    for m, a, b in sets:
                        net = (CoarseSolverEddyF if part == 'kolmo_f' else CoarseSolverEddy)(m['dt_save']*stride, Nc, c, p, forcing=m.get('forcing')).to(dev); e = []
                        for i in range(0, a.shape[0], 8):
                            w = a[i:i+8].to(dev); e.append(rel_l2(net(w, torch.full((w.shape[0],), m['nu'], device=dev)), b[i:i+8].to(dev)))
                        errs.append(float(torch.cat(e).mean()))
                    tab[f'{p}/{c}'] = errs
            best = min(tab, key=lambda k: np.mean(tab[k])); p, c = best.split('/')
            out[f'{part}/{Nc}'] = dict(p=int(p), c=float(c), err=tab[best], err_no_closure=tab['1/0.0'], sets=dirs, table=tab)
            print(part, Nc, 'best p, c =', p, c, 'err', np.round(tab[best], 4), 'without', np.round(tab['1/0.0'], 4), flush=True); json.dump(out, open(F, 'w'), indent=1)
