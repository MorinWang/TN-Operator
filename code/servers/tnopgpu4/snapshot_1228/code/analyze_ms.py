"""Tensor-train dye runs on several test flows (tags ms_{os|sq}_N{N}_c{bond}_s{flow}) against the grid run with the same
maps on the same flow (ms_dense_N{N}_s{flow}). Writes results/mix_ms.json: for every scheme, resolution and bond dimension
the relative L2 difference and the front displacement at steps 4, 8, 12, 16, one entry per flow."""
import json, glob, os, re, numpy as np, torch
R = '/root/tnop/results'; out = {}
def load(tag, s):
    for kind in ('full', 'zoom'):
        f = f'{R}/mix/{tag}_s{s}_{kind}.npy'
        if os.path.exists(f): return torch.tensor(np.load(f).astype(np.float32)).cuda(), kind
    return None, None
for f in sorted(glob.glob(f'{R}/mix_ms_*_N*_c*_s*.json')):
    m = re.match(r'mix_ms_(os|sq)_N(\d+)_c(\d+)_s(\d+)\.json', os.path.basename(f))
    if not m: continue
    sch, N, c, fl = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)); d = json.load(open(f)); key = f'{sch}_N{N}_c{c}'
    e = out.setdefault(key, dict(scheme=sch, N=N, bond=c, flows={})); r = {}
    for s in (4, 8, 12, 16):
        x, k1 = load(f'ms_{sch}_N{N}_c{c}_s{fl}', s); y, k2 = load(f'ms_dense_N{N}_s{fl}', s)
        if x is None or y is None or k1 != k2: continue
        tv = float(((torch.roll(y, -1, 0)-y).abs() + (torch.roll(y, -1, 1)-y).abs()).sum()); rel = float(torch.linalg.norm(x-y)/torch.linalg.norm(y-y.mean()))
        r[s] = dict(rel_l2=rel if np.isfinite(rel) else 1e30, front_shift_cells=float(((x > 0.5) != (y > 0.5)).sum())/max(tv, 1.0), window=(k1 == 'zoom'))
    e['flows'][fl] = dict(steps=r, params=d['steps'][-1].get('params'), sec=float(np.median(d['sec'][1:])) if d.get('sec') else None, steps_done=len(d['steps']) - 1)
for k, e in sorted(out.items()):
    v = [fl['steps'][16]['rel_l2'] for fl in e['flows'].values() if 16 in fl['steps']]; print(k, 'flows', len(e['flows']), 'step-16 difference %', [round(100*x, 2) if x < 1e3 else 'div' for x in v], flush=True)
json.dump(out, open(f'{R}/mix_ms.json', 'w'), indent=1)
