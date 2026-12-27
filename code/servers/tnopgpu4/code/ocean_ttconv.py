"""Bond-dimension convergence of the ocean tracer (ocean_tt.py runs) from the saved final cores, by tensor-train inner products
(float64), normalised as in tt_selfconv.py: ||a - b|| / ||b - mean(b)||. Every tag is compared with the last one.
usage: python ocean_ttconv.py N TAG_A [TAG_B ...] TAG_REF     (tags as given to ocean_tt.py --tag)"""
import sys, json, os, torch
R = '/root/tnop/results/ocean'; N = int(sys.argv[1]); tags = sys.argv[2:]; dev = 'cuda'
load = lambda tag: [c.to(dev).double() for c in torch.load(f'{R}/tt/{tag}_cores.pt', map_location='cpu')]
def dot(A, B):
    E = torch.ones(1, 1, device=dev, dtype=torch.float64)
    for a, b in zip(A, B): E = torch.einsum('ij,isk,jsl->kl', E, a, b)
    return float(E.reshape(-1)[0])
def total(A):
    v = torch.ones(1, device=dev, dtype=torch.float64)
    for a in A: v = v @ a.sum(1)
    return float(v.reshape(-1)[0])
ref = tags[-1]; B = load(ref); bb = dot(B, B); mb = total(B)/N**2; den = max(bb - mb*mb*N**2, 1e-300)**0.5; out = {}
for t in tags[:-1]:
    A = load(t); d2 = dot(A, A) + bb - 2*dot(A, B); out[f'{t}|{ref}'] = dict(rel_l2=max(d2, 0.0)**0.5/den, mean_a=total(A)/N**2, mean_b=mb); print(t, 'vs', ref, out[f'{t}|{ref}'], flush=True)
json.dump(out, open(f'{R}/ttconv_N{N}_{ref}.json', 'w'), indent=1)
