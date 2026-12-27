"""A tracer in real ocean surface currents, stored as a quantics tensor train and moved without ever forming its grid.
Window : 64 x 64 data cells (16 x 16 deg) of a region; fine grid N = 2^L per side, i.e. N/64 fine cells per 0.25 deg data cell.
Tracer : a patch of radius 3 deg (--ic disk) or a striped disk of radius 5 deg (--ic stripes), edge about three fine cells wide, released on day t0.
Step   : one day,  c_new(x) = (G * c)(X_k(x)),  X_k = backward map of day k, G = Gaussian of 0.91 fine cells.
maps   : true    = particles in the true daily currents (RK4, as the labels)
         frozen  = today's currents held fixed
         flowmap = stage k of the learned flow-map operator (forecast from the fields up to day t0)
state  : qtt   = tensor train, transport by cross interpolation (transport.py); departure points are held inside the window
         dense = N x N array on the GPU (Gaussian blur, then bicubic interpolation at the departure points)
usage: python ocean_tt.py --L 16 --maps true --state qtt --rank 128 --tag NAME [--region gulf] [--date 2025-03-01]"""
import argparse, json, math, os, time, numpy as np, torch, torch.nn.functional as F
from qtt import digits_from_xy, xy_from_digits, tt_cross_os, tt_round, tt_params, tt_bonds, tt_coarse, tt_dense, from_sites
from transport import transport_step
from ocean_data import Ocean, rk4, day_of, TMAX, H, W, NSTATIC
from ocean_models import OceanFlowMap, inputs, stage_maps
p = argparse.ArgumentParser()
p.add_argument('--L', type=int, required=True); p.add_argument('--maps', default='true'); p.add_argument('--state', default='qtt'); p.add_argument('--tag', required=True)
p.add_argument('--region', default='gulf'); p.add_argument('--date', default='2025-03-01'); p.add_argument('--steps', type=int, default=TMAX)
p.add_argument('--rank', type=int, default=128); p.add_argument('--chi', type=int, default=None); p.add_argument('--eps', type=float, default=None)
p.add_argument('--sweeps', type=int, default=1); p.add_argument('--ckpt', default='flowmap_s0'); p.add_argument('--save', type=int, default=1); p.add_argument('--ic', default='disk')
a = p.parse_args(); dev = 'cuda'; R = os.environ.get('OCEAN_RESULTS', '/root/tnop/results/ocean'); os.makedirs(f'{R}/tt', exist_ok=True)
WIN = dict(gulf=(32, 40), kuro=(20, 44))[a.region]; S = 64; r0, c0 = WIN; L = a.L; N = 2**L; dx = 2*math.pi/N; sig = 0.91; fine = N/S
ds = Ocean(labels=False); r = ds.regions.index(a.region); t = int(np.where(ds.meta[r]['day'] == day_of(a.date))[0][0])
b = ds.batch([(r, t)], 3, dev, future=TMAX, labels=False); V = torch.cat([b['x'][:, -1:, 1:3], b['fut'][:, :, 1:3]], 1)       # (1,15,2,H,W) true daily currents
if a.maps == 'flowmap':
    cfg = json.load(open(f'{R}/{a.ckpt}.json'))['args']; net = OceanFlowMap(3*cfg['hist']+NSTATIC, TMAX, cfg['kind'], cfg['width'], cfg['nsub'], bool(cfg['free'])).to(dev).eval()
    net.load_state_dict(torch.load(f'{R}/{a.ckpt}.pt', map_location=dev))
    with torch.no_grad(): VS = net.velocities(inputs(ds, b['x'][:, -cfg['hist']:], b['st']), b['x'][:, -1, 1:3], b['mask'])        # (1,14,2,H,W)
def day_map(k, X0):
    """X0 (1,M,2) float32 index coordinates on day k+1 -> where that water was on day k"""
    if a.maps == 'true': return rk4(V[:, k:k+2], X0, 1, 0)[0][0]
    if a.maps == 'frozen': return rk4(V[:, :1].expand(-1, 2, -1, -1, -1), X0, 1, 0)[0][0]
    return stage_maps(VS[:, k:k+1], X0, (1,), cfg['nsub'], fwd_days=(1,))[0][1]
def to_data(P):   # tensor-train coordinates (M,2) float64 in [0,2pi) -> index coordinates of the data grid
    f = P/dx; return torch.stack([c0 - 0.5 + (f[:, 0] + 0.5)/fine, r0 - 0.5 + (f[:, 1] + 0.5)/fine], -1)
def mapfun_of(k):
    def f(P):
        X0 = to_data(P).float()[None]; D = (day_map(k, X0) - X0)[0].double()        # displacement in data cells
        return (P + D*(fine*dx)).clamp(0, 2*math.pi - dx)
    return f
def ic_fun(P):
    x = P[:, 0]/dx - N/2; y = P[:, 1]/dx - N/2; w = 1.5; per = 8*fine
    if a.ic == 'disk': return 0.5*(1 + torch.tanh((12*fine - torch.sqrt(x*x + y*y))/w))                 # a patch of radius 3 deg
    disk = 0.5*(1 + torch.tanh((20*fine - torch.sqrt(x*x + y*y))/w)); band = 0.5*(1 + torch.tanh(torch.sin(2*math.pi*y/per)*(per/(2*math.pi))/w))
    return disk*band                                                                                   # 'stripes': a striped disk of radius 5 deg
def pts_of(dg):
    ix, iy = xy_from_digits(dg); return torch.stack([ix, iy], 1).double()*dx
def tt_zoom(cores, px, py, pb, m):
    """block means on a 2^m x 2^m grid of the sub-square whose pb leading bits are (px, py)"""
    v = torch.ones(1, dtype=cores[0].dtype, device=cores[0].device)
    for c in reversed(cores[pb+m:]): v = c.mean(1) @ v
    T = torch.ones(1, 1, dtype=cores[0].dtype, device=cores[0].device)
    if pb:
        dg = digits_from_xy(torch.tensor([px], device=cores[0].device), torch.tensor([py], device=cores[0].device), pb)[0]
        for k in range(pb): T = T @ cores[k][:, dg[k], :]
    for c in cores[pb:pb+m]: T = (T.reshape(-1, c.shape[0]) @ c.reshape(c.shape[0], -1)).reshape(-1, c.shape[2])
    return from_sites((T @ v).reshape([4]*m))
def cascade(cores, m=9):
    """zoom cascade: each level magnifies by 8 the 1/8 x 1/8 sub-square with the most front in it. Returns images and their squares."""
    out = []; px = py = 0; pb = 0
    while True:
        img = tt_zoom(cores, px, py, pb, min(m, L-pb)); out.append(dict(pb=pb, px=px, py=py, img=(img.clamp(0, 1)*255).byte().cpu().numpy()))
        if pb + 3 + 6 > L: break
        g = (img[1:, :-1] - img[:-1, :-1]).abs() + (img[:-1, 1:] - img[:-1, :-1]).abs(); n = img.shape[0]//8
        sc = F.avg_pool2d(F.pad(g, (0, 1, 0, 1))[None, None], n)[0, 0]; sc[0] = sc[-1] = 0; sc[:, 0] = sc[:, -1] = 0
        j = int(sc.argmax()); px = px*8 + j//8; py = py*8 + j % 8; pb += 3
    return out
def dense_step(c, k):
    """the same step on the full N x N array: Gaussian blur (sigma = 0.91 cells), then bicubic interpolation at the departure points"""
    o = torch.arange(-3, 4, device=dev, dtype=torch.float32); g = torch.exp(-o**2/(2*sig**2)); g = g/g.sum()
    cb = F.conv2d(F.pad(c[None, None], (0, 0, 3, 3), mode='replicate'), g.reshape(1, 1, 7, 1)); cb = F.conv2d(F.pad(cb, (3, 3, 0, 0), mode='replicate'), g.reshape(1, 1, 1, 7))
    out = []; rows = max(1, (1 << 21)//N); mf = mapfun_of(k); xs = torch.arange(N, device=dev, dtype=torch.float64)*dx
    for j in range(0, N, rows):
        Pd = mf(torch.stack(torch.meshgrid(xs[j:j+rows], xs, indexing='ij'), -1).reshape(-1, 2))/dx           # departure points in fine index units, [ix, iy]
        gr = torch.stack([2*Pd[:, 1]/(N-1) - 1, 2*Pd[:, 0]/(N-1) - 1], -1).float()[None, :, None]            # array is c[ix, iy]: width axis = iy
        out.append(F.grid_sample(cb, gr, mode='bicubic', padding_mode='border', align_corners=True)[0, 0, :, 0])
    return torch.cat(out).reshape(N, N)
log = dict(args=vars(a), N=N, fine_cells_per_data_cell=fine, cell_m=0.25*111195/fine, window=[r0, r0+S, c0, c0+S], steps=[])
with torch.no_grad():
    t0 = time.time()
    if a.state == 'dense':
        xs = torch.arange(N, device=dev, dtype=torch.float64)*dx; rows = max(1, (1 << 22)//N)
        c = torch.cat([ic_fun(torch.stack(torch.meshgrid(xs[j:j+rows], xs, indexing='ij'), -1).reshape(-1, 2)).float() for j in range(0, N, rows)]).reshape(N, N)
    else:
        cores, J, nev = tt_cross_os(lambda dg: ic_fun(pts_of(dg)), L, [a.rank]*(L-1), sweeps=2, dev=dev); cores = tt_round(cores, a.chi or a.rank, a.eps); log['ic_evals'] = nev
    print(f'{a.tag}: N = {N} ({fine:g} fine cells per data cell, {log["cell_m"]:.1f} m), initial state in {time.time()-t0:.0f}s', flush=True)
    for j in range(a.steps+1):
        rec = dict(step=j)
        if a.state == 'dense': rec.update(mean=float(c.mean()), numbers=N*N, bytes=4*N*N)
        else: rec.update(mean=float(tt_coarse(cores, min(L, 9)).mean()), numbers=tt_params(cores), bytes=4*tt_params(cores), chi=max(tt_bonds(cores)), bonds=tt_bonds(cores))
        if a.save and j in (0, 7, a.steps):
            if a.state == 'dense':
                f = N//512; np.save(f'{R}/tt/{a.tag}_s{j}_lo.npy', (F.avg_pool2d(c[None, None], f)[0, 0].clamp(0, 1)*255).byte().cpu().numpy())
                if N <= 4096: np.save(f'{R}/tt/{a.tag}_s{j}_full.npy', c.cpu().numpy().astype(np.float16))
            else:
                cas = cascade(cores); np.savez_compressed(f'{R}/tt/{a.tag}_s{j}_cascade.npz', **{f'img{i}': q['img'] for i, q in enumerate(cas)}, squares=np.array([[q['pb'], q['px'], q['py']] for q in cas]))
                if N <= 4096: np.save(f'{R}/tt/{a.tag}_s{j}_full.npy', tt_dense(cores).cpu().numpy().astype(np.float16))
                if j == a.steps: torch.save([q.cpu() for q in cores], f'{R}/tt/{a.tag}_cores.pt')
        log['steps'].append(rec); print(json.dumps({k: v for k, v in rec.items() if k != 'bonds'}), flush=True); json.dump(log, open(f'{R}/tt_{a.tag}.json', 'w'))
        if j == a.steps: break
        torch.cuda.synchronize(); t1 = time.time(); torch.cuda.reset_peak_memory_stats()
        if a.state == 'dense': c = dense_step(c, j)
        else: cores, J, nev = transport_step(cores, mapfun_of(j), sig, a.rank, J=J, sweeps=a.sweeps, chi=a.chi, scheme='os', eps=a.eps); log['evals_per_step'] = nev
        torch.cuda.synchronize(); log.setdefault('sec', []).append(time.time()-t1); log.setdefault('peak_GB', []).append(torch.cuda.max_memory_allocated()/2**30); torch.cuda.empty_cache()      # the card is shared
json.dump(log, open(f'{R}/tt_{a.tag}.json', 'w'))
