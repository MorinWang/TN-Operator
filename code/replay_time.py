"""State and field history against time, every two time units from 30 to 70: four and six dimensions against the
distribution read along the finest history, on the plane of x1 and v1 and on the grid points of each solver. Runs: knd_h/ts70_*.
Writes results/replay/summary_time.json."""
import numpy as np, glob, os, json, re
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'); RP = f'{R}/replay'; SL = f'{R}/knd_h/slices'; rel = lambda a, b: float(np.linalg.norm(a - b)/np.linalg.norm(b))
def pl(tag, t):
    f = f'{RP}/pl_{tag}_t{t}_xv.npy'; return np.load(f).astype(np.float64) if os.path.exists(f) else None
def own(tag, t):
    f = f'{SL}/{tag}_s{t*(20 if "spec" in tag else 5)}_xv.npy'; return np.load(f).astype(np.float64) if os.path.exists(f) else None
TS = list(range(30, 71, 2)); tags = sorted({re.match(r'pl_(ts70_d[23]_.*)_t\d+_xv.npy', os.path.basename(f)).group(1) for f in glob.glob(f'{RP}/pl_ts70_d[23]_*_xv.npy')})
CAND = {2: ('ts70_d2_spec_N256', 'ts70_d2_spec_N128'), 3: ('ts70_d3_dlra_N64_r128', 'ts70_d3_dlra_N64_r64', 'ts70_d3_spec_N32')}
def ref_at(d, t):
    """the finest history that was read at this time (the run on 256^4 points was stopped before time 70)"""
    return next((c for c in CAND[d] if pl(c, t) is not None), None)
out = dict(ref={d: {t: ref_at(d, t) for t in TS} for d in (2, 3)}, times=TS, runs={}, bound={})
for tag in tags:
    d = 3 if '_d3_' in tag else 2; row = {}
    for t in TS:
        ref = ref_at(d, t)
        if ref is None or ref == tag: continue
        A = pl(ref, t); B = pl(tag, t); o = own(tag, t)
        if A is None or B is None: continue
        r = dict(read_fine=rel(B, A), ref=ref)
        if o is not None and o.shape[0] <= 512: s = 512//o.shape[0]; r.update(own=rel(o, A[::s, ::s]), read=rel(B[::s, ::s], A[::s, ::s]), lost=rel(o, B[::s, ::s]), N=o.shape[0])
        row[t] = r
    out['runs'][tag] = row
# bounds on the reference: the two finest histories against each other, and the history with field modes up to 16 against that with 8
for a_, b_, key in (('ts70_d2_spec_N128', 'ts70_d2_spec_N256', 'N128_vs_N256'), ('ts70_d2_spec_N128_K16', 'ts70_d2_spec_N128', 'K16_vs_K8'), ('ts70_d2_spec_N64', 'ts70_d2_spec_N128', 'N64_vs_N128'), ('ts70_d3_spec_N32', 'ts70_d3_dlra_N64_r64', 'd3_N32_vs_r64'), ('ts70_d3_dlra_N64_r64', 'ts70_d3_dlra_N64_r128', 'd3_r64_vs_r128')):
    out['bound'][key] = {t: rel(pl(a_, t), pl(b_, t)) for t in TS if pl(a_, t) is not None and pl(b_, t) is not None}
json.dump(out, open(f'{RP}/summary_time.json', 'w'), indent=1); print('references', {d: sorted(set(v for v in out['ref'][d].values() if v)) for d in (2, 3)})
for tag, row in out['runs'].items():
    print(tag, ' '.join(f"{t}:{100*row[t]['own']:.1f}/{100*row[t]['read']:.2f}" for t in (30, 36, 40, 44, 50, 60, 70) if t in row and 'own' in row[t]))
for k, v in out['bound'].items(): print(k, ' '.join(f'{t}:{100*x:.3f}' for t, x in v.items() if t in (30, 36, 40, 44, 50, 56, 60, 70)))
