"""Convergence in the bond dimension where no grid reference can exist: relative L2 difference between two tensor-train
dye states of the same run at different bond dimensions, computed from the saved cores by tensor-train inner products
(float64), with the same normalisation as the grid comparison: ||a - b|| / ||b - mean(b)||.
usage: python tt_selfconv.py N TAG_A TAG_B [TAG_C ...]   (every tag is compared with the last one, the most accurate)"""
import sys, json, os, torch
R = '/root/tnop/results'; N = int(sys.argv[1]); tags = sys.argv[2:]; dev = 'cuda'
def load(tag, s):
    f = f'{R}/mix/{tag}_s{s}_cores.pt'; return [c.to(dev).double() for c in torch.load(f, map_location='cpu')] if os.path.exists(f) else None
def dot(A, B):
    E = torch.ones(1, 1, device=dev, dtype=torch.float64)
    for a, b in zip(A, B): E = torch.einsum('ij,isk,jsl->kl', E, a, b)
    return float(E.reshape(-1)[0])
def total(A):
    v = torch.ones(1, device=dev, dtype=torch.float64)
    for a in A: v = v @ a.sum(1)
    return float(v.reshape(-1)[0])
out = {}; ref = tags[-1]
for s in (4, 8, 12, 16):
    B = load(ref, s)
    if B is None: continue
    bb = dot(B, B); mb = total(B)/N**2; den = max(bb - mb*mb*N**2, 1e-300)**0.5
    for t in tags[:-1]:
        A = load(t, s)
        if A is None: continue
        d2 = dot(A, A) + bb - 2*dot(A, B); r = dict(rel_l2=max(d2, 0.0)**0.5/den, mean_a=total(A)/N**2, mean_b=mb); out.setdefault(f'{t}|{ref}', {})[s] = r
        print(t, 'vs', ref, 'step', s, {k: round(v, 6) for k, v in r.items()}, flush=True)
json.dump(out, open(f'{R}/selfconv_N{N}_{ref}.json', 'w'), indent=1)
