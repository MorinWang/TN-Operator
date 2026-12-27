"""The closure question as a test (item 4 of the b2d stream).
Does a learned flow map that reads an Nc x Nc grid beat the pseudo-spectral solver on the same grid?
For every test set and coarse grid, every learned row (grouped over seeds) is compared flow by flow with the solver rows
coarse{Nc} (2/3 rule), coarse{Nc}p (3/2 padding rule) and coarse{Nc}e (padded, with the fitted eddy damping):
   ratio      mean over flows of (seed-averaged learned error / solver error); below 1 the learned map is better
   wins       number of flows on which the learned map is better
   pass30     ratio <= 0.7 (the 30 % margin set in 02_workload.md, risk one)
for the one-step error and the rollout error after 4, 8, 16 steps and the last step. Also written: the fraction of the
enstrophy and of the energy of each test set that lies beyond each coarse grid (how much the grid under-resolves).
usage: python b2d_closure.py   (reads eval_closure.json and eval_kolmo.json, writes closure.json)"""
import json, os, re, glob, numpy as np, torch
torch.set_num_threads(2)
R = '/root/tnop/results/b2d'; out = dict(decay={}, kolmo={}, unresolved={})
def group(models):
    g = {}
    for spec, r in models.items():
        if not r.get('oom') and 'one' in r: g.setdefault(re.sub(r'_s\d+(?=$|@)', '', spec), []).append(r)
    return g
def metric(rs, key):   # (seeds, flows)
    if key == 'one': return np.array([r['one'] for r in rs])
    k = int(key[4:]) if key != 'roll_end' else len(rs[0]['roll'][0]); return np.array([[q[k-1] for q in r['roll']] for r in rs])
def compare(g, learned, solver, keys):
    res = {}
    for key in keys:
        if key.startswith('roll') and key != 'roll_end' and int(key[4:]) > len(g[learned][0]['roll'][0]): continue
        a = metric(g[learned], key); b = metric(g[solver], key)[0]; ratio = a.mean(0)/b
        res[key] = dict(learned=float(a.mean()), learned_sd=float(a.std(ddof=1)) if a.size > 1 else 0.0, learned_sd_seed=float(a.mean(1).std(ddof=1)) if a.shape[0] > 1 else 0.0,
                        solver=float(b.mean()), solver_sd=float(b.std(ddof=1)) if b.size > 1 else 0.0, ratio=float(ratio.mean()), ratio_sd=float(ratio.std(ddof=1)) if ratio.size > 1 else 0.0,
                        ratio_of_means=float(a.mean()/b.mean()), wins=int((ratio < 1).sum()), flows=int(ratio.size), seeds=int(a.shape[0]), pass30=bool(ratio.mean() <= 0.7))
    return res
KEYS = ['one', 'roll4', 'roll8', 'roll16', 'roll_end']
for part, f in (('decay', 'eval_closure'), ('kolmo', 'eval_kolmo')):
    if not os.path.exists(f'{R}/{f}.json'): continue
    for test, o in json.load(open(f'{R}/{f}.json')).items():
        g = group(o['models']); t = out[part].setdefault(test, dict(N=o['N'], nu=o['nu'], dt=o['dt'], pairs={}))
        for name in sorted(g):
            m = re.search(r'_Nc(\d+)', name)
            if not m or name.startswith('lag0'): continue
            for sol in (f'coarse{m.group(1)}', f'coarse{m.group(1)}p', f'coarse{m.group(1)}e', f'coarse{m.group(1)}pf', f'coarse{m.group(1)}ef'):
                if sol in g: t['pairs'][f'{name}|{sol}'] = compare(g, name, sol, KEYS)
        t['no_learning'] = {n: {k: float(metric(g[n], k).mean()) for k in KEYS if not (k[4:].isdigit() and int(k[4:]) > len(g[n][0]['roll'][0]))} for n in g if re.match(r'(coarse|lag0|persist)', n)}
# how much of each test set lies beyond a coarse grid (first, middle and last frame of every flow); on the CPU, kept in unresolved.json
UF = f'{R}/unresolved.json'; out['unresolved'] = json.load(open(UF)) if os.path.exists(UF) else {}
for root in ('/root/tnop/data/decay', '/root/tnop/data/kolmo'):
    for d in sorted(glob.glob(f'{root}/N*_test*')):
        key = os.path.basename(root) + '/' + os.path.basename(d); fs = sorted(glob.glob(f'{d}/w_*.npy'))[:8]
        if not fs or not os.path.exists(f'{d}/meta.json') or out['unresolved'].get(key, {}).get('n_flows') == len(fs): continue
        acc = {}
        for f in fs:
            w = np.load(f, mmap_mode='r'); T = w.shape[0]
            for j in (0, T//2, T-1):
                wh = torch.fft.fft2(torch.tensor(np.ascontiguousarray(w[j]))); N = wh.shape[-1]; k = torch.fft.fftfreq(N, 1.0/N); kx, ky = torch.meshgrid(k, k, indexing='ij')
                Z = wh.abs()**2; k2 = kx**2+ky**2; E = torch.where(k2 > 0, Z/k2.clamp_min(1), torch.zeros_like(Z))
                for Nc in (16, 32, 64, 128):
                    hi = (kx.abs() >= Nc/2) | (ky.abs() >= Nc/2); lo23 = (kx.abs() >= Nc/3) | (ky.abs() >= Nc/3)
                    acc.setdefault(f'enstrophy_beyond_{Nc}', []).append(float(Z[hi].sum()/Z.sum())); acc.setdefault(f'energy_beyond_{Nc}', []).append(float(E[hi].sum()/E.sum()))
                    acc.setdefault(f'enstrophy_beyond_{Nc}_dealiased', []).append(float(Z[lo23].sum()/Z.sum())); acc.setdefault(f'energy_beyond_{Nc}_dealiased', []).append(float(E[lo23].sum()/E.sum()))
                del wh, Z, E
        out['unresolved'][key] = dict({k: float(np.mean(v)) for k, v in acc.items()}, n_flows=len(fs)); json.dump(out['unresolved'], open(UF, 'w'), indent=1)
json.dump(out, open(f'{R}/closure.json', 'w'), indent=1)
for part in ('decay', 'kolmo'):
    for test, t in out[part].items():
        print(f'\n== {part} {test}'); print(f"{'learned | solver':42s} {'one-step: learned / solver / ratio':>40s} {'rollout end: learned / solver / ratio':>44s}  wins(one,roll)")
        for pr, c in t['pairs'].items():
            a, b = c['one'], c['roll_end']
            print(f"{pr:42s} {100*a['learned']:8.3f} {100*a['solver']:8.3f}  {a['ratio']:5.2f} ± {a['ratio_sd']:4.2f}{'*' if a['pass30'] else ' '} {100*b['learned']:12.2f} {100*b['solver']:8.2f}  {b['ratio']:5.2f} ± {b['ratio_sd']:4.2f}{'*' if b['pass30'] else ' '}   {a['wins']}/{a['flows']} {b['wins']}/{b['flows']}")
