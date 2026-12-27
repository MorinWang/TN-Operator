"""Nested zooms of a dye field stored as a tensor train, rendered by point evaluation only (no grid is formed).
usage: python render_tt.py TAG STEP [levels]   -> results/mix/TAG_sSTEP_zooms.npz
Level 0 is the whole domain; each further level is 8x closer, centred on the place where the previous
level has the most front. Every level is a 512x512 image of point samples."""
import sys, math, numpy as np, torch
from qtt import *
tag, step = sys.argv[1], int(sys.argv[2]); nlev = int(sys.argv[3]) if len(sys.argv) > 3 else 5; dev = 'cuda'; R = '/root/tnop/results/mix'
cores = [c.to(dev).float() for c in torch.load(f'{R}/{tag}_s{step}_cores.pt')]; L = len(cores); N = 2**L; P = 512; out = dict(N=N); x0, y0, width = 0, 0, N
ch = max(2048, int(1.5e8/max(c.shape[2] for c in cores)**2))
with torch.no_grad():
    for lev in range(nlev):
        st = max(1, width//P); n = min(P, width)
        ix = (x0 + torch.arange(n, device=dev)*st) % N; iy = (y0 + torch.arange(n, device=dev)*st) % N; IX, IY = torch.meshgrid(ix, iy, indexing='ij')
        img = tt_eval(cores, digits_from_xy(IX.reshape(-1), IY.reshape(-1), L), chunk=ch).reshape(n, n); out[f'img{lev}'] = img.cpu().numpy().astype(np.float16); out[f'win{lev}'] = np.array([x0, y0, width])
        if width <= 64: break
        # next window: 1/8 of this one, centred on the cell block with the largest total variation
        tv = (img[1:, :-1] - img[:-1, :-1]).abs() + (img[:-1, 1:] - img[:-1, :-1]).abs(); b = (n-1)//8; tvb = tv[:8*b, :8*b].reshape(8, b, 8, b).sum((1, 3))
        i, j = np.unravel_index(int(tvb.argmax()), (8, 8)); x0 = (x0 + i*b*st) % N; y0 = (y0 + j*b*st) % N; width = max(64, width//8)
np.savez_compressed(f'{R}/{tag}_s{step}_zooms.npz', **out); print(tag, step, {k: (v.shape if hasattr(v, 'shape') and v.ndim == 2 else v.tolist() if hasattr(v, 'tolist') else v) for k, v in out.items()})
