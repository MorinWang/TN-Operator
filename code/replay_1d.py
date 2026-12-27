"""One space and one velocity dimension: state and field history of coarse Fourier grids against an independent truth, the state of a grid
on 4,096 x 4,096 points that resolves the distribution. Also: the reading along the history of the fine grid
against its own state (validation of the reading past saturation), and the two finest grids against each other.
Writes results/replay/summary_1d.json."""
import numpy as np, os, json
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'); RP = f'{R}/replay'; SL = f'{R}/knd_h/slices'; rel = lambda a, b: float(np.linalg.norm(a - b)/np.linalg.norm(b))
st = lambda N, t: (np.load(f'{SL}/ts70_d1_N{N}_s{t*20}_xv.npy').astype(np.float64) if os.path.exists(f'{SL}/ts70_d1_N{N}_s{t*20}_xv.npy') else None)
pl = lambda N, t: (np.load(f'{RP}/pl_ts70_d1_N{N}_t{t}_xv.npy').astype(np.float64) if os.path.exists(f'{RP}/pl_ts70_d1_N{N}_t{t}_xv.npy') else None)
TR = 8192 if st(8192, 30) is not None else 4096; out = dict(truth=TR, times=list(range(30, 71, 2)), runs={}, check={})
for t in out['times']:
    T = st(TR, t)
    if T is None: continue
    c = {}
    if pl(TR, t) is not None: c['read_vs_state'] = rel(pl(TR, t), T)
    if TR == 8192 and st(4096, t) is not None: c['4096_vs_8192'] = rel(st(4096, t), T)
    out['check'][t] = c
    for N in (32, 64, 128, 256):
        o = st(N, t); p = pl(N, t)
        if o is None: continue
        s = 512//N; r = dict(own=rel(o, T[::s, ::s]))
        if p is not None: r.update(read=rel(p[::s, ::s], T[::s, ::s]), read_fine=rel(p, T))
        out['runs'].setdefault(str(N), {})[t] = r
json.dump(out, open(f'{RP}/summary_1d.json', 'w'), indent=1)
print('truth grid', TR); print('time  ' + ''.join(f'| N={N}: state  read  ' for N in (32, 64, 128, 256)) + '| truth: read vs state, 4096 vs 8192')
for t in out['times']:
    if t not in out['check']: continue
    print(f'{t:4d}  ' + ''.join(('| ' + ' '.join(f"{100*out['runs'][str(N)][t][k]:7.3f}" if k in out['runs'].get(str(N), {}).get(t, {}) else '      -' for k in ('own', 'read')) + '  ').ljust(22) for N in (32, 64, 128, 256)) + '| ' + ' '.join(f'{100*v:.4f}' for v in out['check'][t].values()))
