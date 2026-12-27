"""Assets for the method diagram: the grid points that one pull-back step actually reads (1,024^2, bond 64),
arrows from a subset of them to their departure points, the singular values before truncation, and the fields."""
import json, math, numpy as np, torch
from qtt import *
from common import *
from models import FlowMapNO
from transport import backtrace, Transporter
dev = 'cuda'; R = '/root/tnop/results'; N = 1024; L = 10; dx = 2*math.pi/N; dt = 0.5; sig = 0.91; kappa = (sig*dx)**2/(2*dt); nu = 5e-4; chi = 64
W = torch.tensor(np.load('/root/tnop/data/decay/N256_test/w_02000.npy')[::2]).to(dev)
cfg = json.load(open(f'{R}/lagA.json'))['args']; net = FlowMapNO(dt, cfg['Nc'], cfg['K'], cfg['width'] or 32, cfg['modes'] or 16).to(dev).eval(); net.load_state_dict(torch.load(f'{R}/lagA.pt'))
xs = torch.arange(N, device=dev, dtype=torch.float64)*dx; X = torch.stack(torch.meshgrid(xs, xs, indexing='ij'), -1).reshape(-1, 2)
c = (0.5*(1+torch.tanh((1.2-torch.sqrt((X[:, 0]-math.pi)**2+(X[:, 1]-math.pi)**2))/(1.5*dx)))).reshape(N, N).float(); w = W[0:1].clone()
with torch.no_grad():
    for j in range(8):          # advance the dye densely to step 8, then record one tensor-train step
        V = net.velocities(w, torch.full((1,), nu, device=dev))[0]; w = net(w, torch.full((1,), nu, device=dev))
        c = sample_periodic(diffuse(c[None], kappa*dt)[:, None], backtrace(V, X, dt).float().reshape(1, N, N, 2), 'bicubic')[0, 0]
    cores, _ = tt_svd(c.double(), chi=chi); V = net.velocities(w, torch.full((1,), nu, device=dev))[0]; tr = Transporter(cores, sig)
    def fun(dg):
        ix, iy = xy_from_digits(dg); return tr.values(backtrace(V, torch.stack([ix, iy], 1).double()*dx, dt))
    cross, J, nev = tt_cross_os(fun, L, [chi]*(L-1), sweeps=1); rec = []
    cross, J, nev = tt_cross_os(fun, L, [chi]*(L-1), J=J, sweeps=1, record=rec)         # warm start, as in a run
    dg = torch.cat(rec).to(dev); ix, iy = xy_from_digits(dg); pts = torch.unique(ix*N + iy); px, py = (pts // N), (pts % N)
    sub = pts[torch.randperm(len(pts), device=dev)[:400]]; P = torch.stack([sub // N, sub % N], 1).double()*dx; Dp = backtrace(V, P, dt)
    # singular values at the middle bond before truncation
    cs = [q.clone() for q in cross]
    for k in range(L-1):
        r0, d, r1 = cs[k].shape; Q, Rm = torch.linalg.qr(cs[k].reshape(r0*d, r1)); cs[k] = Q.reshape(r0, d, -1); cs[k+1] = torch.einsum('ab,bsc->asc', Rm, cs[k+1])
    sv = []
    for k in range(L-1, 0, -1):
        r0, d, r1 = cs[k].shape; U, s, Vh = torch.linalg.svd(cs[k].reshape(r0, d*r1), full_matrices=False); sv.append(s.cpu().numpy()); cs[k] = Vh.reshape(-1, d, r1); cs[k-1] = torch.einsum('asb,bc->asc', cs[k-1], U*s)
    new = tt_round(cross, chi); cnew = sample_periodic(diffuse(c[None], kappa*dt)[:, None], backtrace(V, X, dt).float().reshape(1, N, N, 2), 'bicubic')[0, 0]
    print('points read', len(pts), 'of', N*N, '=', len(pts)/N**2, '| evaluations', nev, '| error vs grid', float(torch.linalg.norm(tt_dense(new)-cnew.double())/torch.linalg.norm(cnew.double())))
    np.savez_compressed(f'{R}/viz_points.npz', old=c.cpu().numpy().astype(np.float16), new=tt_dense(new).cpu().numpy().astype(np.float16), px=px.cpu().numpy().astype(np.int16), py=py.cpu().numpy().astype(np.int16),
                        arr_from=Dp.cpu().numpy().astype(np.float32), arr_to=P.cpu().numpy().astype(np.float32), sv_mid=sv[(L-1)//2], bonds_cross=np.array(tt_bonds(cross)), bonds_new=np.array(tt_bonds(new)),
                        wc=resample(w, 64)[0].cpu().numpy().astype(np.float32), nev=nev, npts=len(pts))
