"""Compare dye fields of the mixing runs: maps of a model against the maps of the simulation, and every
tensor-train run against the dense run that used the same maps. Whole fields where they were saved (N <= 4096),
otherwise the fixed 512-cell window that every run saves."""
import json, glob, os, numpy as np, torch
R = '/root/tnop/results'; out = {}
def load(tag, s, kind):
    f = f'{R}/mix/{tag}_s{s}_{kind}.npy'; return torch.tensor(np.load(f).astype(np.float32)).cuda() if os.path.exists(f) else None
def cmp(a, b):
    tv = float(((torch.roll(b, -1, 0)-b).abs() + (torch.roll(b, -1, 1)-b).abs()).sum())      # front length in cells (times 4/pi)
    return dict(rel_l2=float(torch.linalg.norm(a-b)/torch.linalg.norm(b-b.mean())), front_shift_cells=float(((a > 0.5) != (b > 0.5)).sum())/max(tv, 1.0), tv=tv)
pairs = [(f'{a}_dense_N{N}', f'dns_dense_N{N}') for N in (1024, 2048, 4096, 8192, 16384) for a in ('lag', 'lag0', 'coarse64', 'coarse128')]
for f in sorted(glob.glob(f'{R}/mix_*.json')):
    try: ar = json.load(open(f))['args']
    except Exception: continue
    if ar.get('state') == 'qtt': pairs.append((os.path.basename(f)[4:-5], f"{ar['maps']}_dense_N{ar['N']}"))
for a, b in pairs:
    for s in (4, 8, 12, 16):
        kind = 'full'; x, y = load(a, s, kind), load(b, s, kind)
        if x is None or y is None:
            kind = 'zoom'; x, y = load(a, s, kind), load(b, s, kind)
        if x is None or y is None: continue
        r = cmp(x, y); r['window'] = (kind == 'zoom'); out.setdefault(f'{a}|{b}', {})[s] = r
        print(a, 'vs', b, 'step', s, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
json.dump(out, open(f'{R}/mix_compare.json', 'w'), indent=1)
