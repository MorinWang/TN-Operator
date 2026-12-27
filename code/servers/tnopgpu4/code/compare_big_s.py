"""Whole-field comparison of a tensor-train dye run with the dense computation at a resolution where the dense
field is too large to keep on disk: the dense run is repeated in memory and compared with the saved cores.
usage: python compare_big_s.py N TAG [CKPT] [SEED]   (SEED picks the test flow, as mixing.py --seed; default 2000)"""
import sys, json, math, numpy as np, torch
from qtt import *
from common import *
from models import FlowMapNO
from transport import backtrace
N = int(sys.argv[1]); tag = sys.argv[2]; ck = sys.argv[3] if len(sys.argv) > 3 else 'lagA'; SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 2000; dev = 'cuda'; R = '/root/tnop/results'
dx = 2*math.pi/N; dt = 0.5; sig = 0.91; kappa = (sig*dx)**2/(2*dt); nu = 5e-4
W = torch.tensor(np.load(f'/root/tnop/data/decay/N256_test/w_{SEED:05d}.npy')[::2]).to(dev)
cfg = json.load(open(f'{R}/{ck}.json'))['args']; net = FlowMapNO(dt, cfg['Nc'], cfg['K'], cfg['width'] or 32, cfg['modes'] or 16).to(dev).eval(); net.load_state_dict(torch.load(f'{R}/{ck}.pt'))
xs = torch.arange(N, device=dev, dtype=torch.float64)*dx; out = {}
with torch.no_grad():
    c = torch.cat([(0.5*(1+torch.tanh((1.2-torch.sqrt((X[:, 0]-math.pi)**2+(X[:, 1]-math.pi)**2))/(1.5*dx)))).float() for X in (torch.stack(torch.meshgrid(xs[b:b+256], xs, indexing='ij'), -1).reshape(-1, 2) for b in range(0, N, 256))]).reshape(N, N)
    w = W[0:1].clone()
    for j in range(1, 17):
        V = net.velocities(w, torch.full((1,), nu, device=dev))[0]; w = net(w, torch.full((1,), nu, device=dev)); cd = diffuse(c[None], kappa*dt)[0]; rows = []
        for b in range(0, N, 256):
            Xb = torch.stack(torch.meshgrid(xs[b:b+256], xs, indexing='ij'), -1).reshape(-1, 2); rows.append(sample_periodic(cd[None, None], backtrace(V, Xb, dt).float()[None, :, None, :], 'bicubic')[0, 0, :, 0])
        c = torch.cat(rows).reshape(N, N); del cd, rows
        if j % 4 == 0:
            q = tt_dense([t.to(dev).float() for t in torch.load(f'{R}/mix/{tag}_s{j}_cores.pt')])
            tv = float(((torch.roll(c, -1, 0)-c).abs() + (torch.roll(c, -1, 1)-c).abs()).sum()); d = q - c
            out[j] = dict(rel_l2=float(torch.linalg.vector_norm(d)/torch.linalg.vector_norm(c - c.mean())), front_shift_cells=float(((q > 0.5) != (c > 0.5)).sum())/tv, tv=tv)
            print(tag, 'step', j, out[j], flush=True); del q, d
json.dump(out, open(f'{R}/compare_big_{tag}.json', 'w'), indent=1)
