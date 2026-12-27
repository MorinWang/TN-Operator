"""Table of the field-history comparison (knd_replay.py): for every solver run with a stored field history, the distribution on
the (x1, v1) plane (i) as the solver holds it and (ii) as read along its field history, each against the distribution read
along the reference history, on the grid points of the solver. Writes results/replay/summary.json."""
import numpy as np, glob, os, json, re, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'); RP = f'{R}/replay'; SL = f'{R}/knd_h/slices'
def pl(tag, t):
    f = f'{RP}/pl_{tag}_t{t}_xv.npy'; return np.load(f).astype(np.float64) if os.path.exists(f) else None
def own(tag, t):
    per = 20 if 'dt05' in tag else (40 if 'dt025' in tag else 5); f = f'{SL}/{tag}_s{t*per}_xv.npy'; return np.load(f).astype(np.float64) if os.path.exists(f) else None
rel = lambda a, b: float(np.linalg.norm(a - b)/np.linalg.norm(b))
REF = {2: next(t for t in ('ts_obl_d2_spec_N128_dt05', 'ts_obl_d2_spec_N64_dt05') if pl(t, 50) is not None), 3: next((t for t in ('ts_obl_d3_dlra_N64_r128_n4', 'ts_obl_d3_dlra_N64_r64_n4', 'ts_obl_d3_spec_N32_dt05') if pl(t, 50) is not None), None)}
out = dict(ref=REF, runs={}); tags = sorted({re.match(r'pl_(.*)_t\d+_xv.npy', os.path.basename(f)).group(1) for f in glob.glob(f'{RP}/pl_*_xv.npy')})
for tag in tags:
    d = 3 if '_d3_' in tag else 2; ref = REF[d]; row = {}
    if ref is None: continue
    for t in (10, 20, 30, 40, 50):
        A = pl(ref, t); B = pl(tag, t); o = own(tag, t)
        if A is None or B is None: continue
        r = dict(rep=rel(B, A))
        if o is not None:
            st = 512//o.shape[0]; a = A[::st, ::st]; b = B[::st, ::st]; r.update(own=rel(o, a), rep_n=rel(b, a), lost=rel(o, b), N=o.shape[0])
        row[t] = r
    out['runs'][tag] = row
json.dump(out, open(f'{RP}/summary.json', 'w'), indent=1)
print('reference histories:', REF)
print(f"{'run':38s}" + ''.join(f'| t={t}: own   read  lost ' for t in (20, 30, 40, 50)))
for tag, row in out['runs'].items():
    print(f'{tag:38s}' + ''.join(('| ' + ' '.join(f"{100*row[t][k]:5.1f}" if k in row.get(t, {}) else '    -' for k in ('own', 'rep_n', 'lost')) + '      ')[:24] if t in row else '|' + ' '*23 for t in (20, 30, 40, 50)))
