"""Check the grid-free QTT transport against the same step done on the dense grid (N <= 4096)."""
import sys, math, time, numpy as np, torch
from qtt import *
from common import *
from models import FlowMapNO
from transport import transport_step, Transporter, backtrace
dev = 'cuda'; dt = 0.5; N = int(sys.argv[1]); rank = int(sys.argv[2]); nsteps = int(sys.argv[3]); sweeps = int(sys.argv[4]) if len(sys.argv) > 4 else 1; chi = int(sys.argv[5]) if len(sys.argv) > 5 else None; scheme = sys.argv[6] if len(sys.argv) > 6 else 'os'
L = int(math.log2(N)); dx = 2*math.pi/N; sig = 0.91; kappa = (sig*dx)**2/(2*dt)
W = torch.tensor(np.load('/root/tnop/data/decay/N256_test/w_02000.npy')[::2]).to(dev)
op = FlowMapNO(dt, 64, 4, learn=False).to(dev)
X = grid_points(N, dev)[0]; r = torch.sqrt((X[..., 0]-math.pi)**2 + (X[..., 1]-math.pi)**2)
c = 0.5*(1+torch.tanh((1.2-r)/(1.5*dx))).double()
cores, e0 = tt_svd(c, chi=rank); print(f'N={N} rank {rank}: initial TT-SVD error {e0:.2e}, params {tt_params(cores)}', flush=True)
# stencil check: QTT stencil values vs dense diffuse+bicubic at random points
with torch.no_grad():
    V = op.velocities(W[0:1], None)[0]
    pts = torch.rand(20000, 2, device=dev, dtype=torch.float64)*2*math.pi
    a = Transporter(cores, sig).values(pts)
    b = sample_periodic(diffuse(tt_dense(cores)[None].float(), kappa*dt)[:, None], pts.float()[None, :, None, :], 'bicubic')[0, 0, :, 0].double()
    print(f'stencil vs dense diffuse+bicubic at 20000 random points: max abs diff {float((a-b).abs().max()):.3e}, rms {float((a-b).pow(2).mean().sqrt()):.3e}', flush=True)
    J = None; cd = c.float()
    for j in range(nsteps):
        V = op.velocities(W[j:j+1], None)
        Xd = op.flow_map(V, N); cd = sample_periodic(diffuse(cd[None], kappa*dt)[:, None], Xd, 'bicubic')[0, 0]
        t0 = time.time(); cores, J, nev = transport_step(cores, lambda P: backtrace(V[0], P, dt), sig, rank, J=J, sweeps=sweeps, chi=chi, scheme=scheme); tq = time.time()-t0
        q = tt_dense(cores); ref = cd.double(); opt = tt_svd(ref, chi=(chi or rank))[1]
        print(f'step {j+1}: QTT vs dense {float(torch.linalg.norm(q-ref)/torch.linalg.norm(ref)):.4f} | best rank-{rank} of dense {opt:.4f} | evals {nev} = {nev/N**2:.3f} N^2 | {tq:.1f}s | mean {float(q.mean()):.5f} vs {float(ref.mean()):.5f}', flush=True)
