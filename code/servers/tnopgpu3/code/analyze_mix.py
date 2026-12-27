"""Compare dye fields of the mixing runs: learned maps vs DNS maps, tensor train vs dense grid."""
import json, glob, os, numpy as np, torch
R = '/root/tnop/results'; out = {}
def load(tag, s):
    f = f'{R}/mix/{tag}_s{s}_full.npy'; return torch.tensor(np.load(f).astype(np.float32)).cuda() if os.path.exists(f) else None
def cmp(a, b):
    tv = float(((torch.roll(b, -1, 0)-b).abs() + (torch.roll(b, -1, 1)-b).abs()).sum())      # interface length in cells
    return dict(rel_l2=float(torch.linalg.norm(a-b)/torch.linalg.norm(b-b.mean())), front_shift_cells=float(((a > 0.5) != (b > 0.5)).sum())/max(tv, 1.0), tv=tv)
pairs = [('lag_dense_N{N}', 'dns_dense_N{N}'), ('lag0_dense_N{N}', 'dns_dense_N{N}'), ('coarse64_dense_N{N}', 'dns_dense_N{N}'), ('coarse128_dense_N{N}', 'dns_dense_N{N}')] + [(os.path.basename(f)[4:-5], 'lag_dense_N{N}') for f in glob.glob(f'{R}/mix_lag_qtt_N*.json')]
for N in (1024, 4096):
    for a, b in pairs:
        a, b = a.format(N=N), b.format(N=N)
        if f'N{N}' not in a: continue
        for s in (4, 8, 12, 16):
            x, y = load(a, s), load(b, s)
            if x is None or y is None: continue
            out.setdefault(f'{a}|{b}', {})[s] = cmp(x, y)
            print(a, 'vs', b, 'step', s, {k: round(v, 4) for k, v in out[f'{a}|{b}'][s].items()}, flush=True)
json.dump(out, open(f'{R}/mix_compare.json', 'w'), indent=1)
