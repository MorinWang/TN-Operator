"""Train the operator of klearn_model.py.
Stage 1 (supervised): relative error of the electric-field history over the long step.
Stage 2 (joint): the same plus the end-to-end error of f after the K-stage map (gather differentiable in the departure points),
measured on random phase-space points against the map with the true stage fields.
Checkpoints <name>_sup.pt and <name>_e2e.pt in /root/tnop/results/klearn/models, log in results/klearn/train_<name>.json."""
import argparse, glob, json, os, time, numpy as np, torch
from klearn_common import *
from klearn_model import *
p = argparse.ArgumentParser()
p.add_argument('--M', type=int, required=True); p.add_argument('--feats', default='mom'); p.add_argument('--hist', type=int, default=0); p.add_argument('--seed', type=int, default=0)
p.add_argument('--name', required=True); p.add_argument('--data', default='/root/tnop/data/klearn/train64'); p.add_argument('--ntraj', type=int, default=200); p.add_argument('--nval', type=int, default=20)
p.add_argument('--iters1', type=int, default=20000); p.add_argument('--iters2', type=int, default=4000); p.add_argument('--bs', type=int, default=128); p.add_argument('--bs2', type=int, default=16)
p.add_argument('--npts', type=int, default=16384); p.add_argument('--lr', type=float, default=1e-3); p.add_argument('--lr2', type=float, default=2e-4); p.add_argument('--width', type=int, default=64)
p.add_argument('--layers', type=int, default=4); p.add_argument('--lam', type=float, default=1.0); p.add_argument('--aug', type=int, default=1)
a = p.parse_args(); dev = 'cuda'; M = a.M; torch.manual_seed(a.seed); np.random.seed(a.seed); R = '/root/tnop/results/klearn'; os.makedirs(f'{R}/models', exist_ok=True)
files = sorted(glob.glob(f'{a.data}/traj_*.npz')); val_files = files[-a.nval:]; files = files[:len(files)-a.nval][:a.ntraj]
def load(fs):
    Z = [np.load(f) for f in fs]; g = lambda k: torch.tensor(np.stack([z[k] for z in Z])).to(torch.complex64).to(dev)
    fs_ = torch.tensor(np.stack([np.load(f.replace('.npz', '_f.npy')) for f in fs]))          # (T, 13, 32,32,32,32) float16, kept on the CPU
    return dict(rho=g('rho'), mom=g('mom'), ball=g('ball'), gbg=g('gbg'), f=fs_, fevery=int(Z[0]['fevery']))
D = load(files); V = load(val_files); T = D['rho'].shape[0]; S = D['rho'].shape[1] - 1; print(f'{T} training trajectories, {len(val_files)} validation, {S} steps', flush=True)
SGN = torch.tensor([[1, -1, 1, 1, -1, 1], [1, 1, -1, 1, -1, 1]], device=dev, dtype=torch.float32); PERM = [0, 2, 1, 5, 4, 3]
def augment(b, op):
    """reflections and the swap of the two axes act on the mode table (and on the components of current and pressure)"""
    fx, fy, sw = op & 1, (op >> 1) & 1, (op >> 2) & 1; out = {}
    for k, v in b.items():
        if k in ('hflag', 'f', 't', 'n'): out[k] = v; continue
        w = v.reshape(*v.shape[:-1], 2*Kc+1, 2*Kc+1)
        if fx: w = w.flip(-2)
        if fy: w = w.flip(-1)
        if sw: w = w.transpose(-1, -2)
        w = w.reshape(v.shape)
        if k in ('mom', 'hmom'):
            if fx: w = w*SGN[0][:, None]
            if fy: w = w*SGN[1][:, None]
            if sw: w = w[:, PERM]
        out[k] = w
    return out
def batch(Dd, B, gen, with_f=False):
    Tn = Dd['rho'].shape[0]; t = torch.randint(0, Tn, (B,), device=dev, generator=gen)
    if with_f: n = torch.randint(0, (S - M)//Dd['fevery'] + 1, (B,), device=dev, generator=gen)*Dd['fevery']
    else: n = torch.randint(0, S - M + 1, (B,), device=dev, generator=gen)
    hn = n - M; b = dict(mom=Dd['mom'][t, n], ball=Dd['ball'][t, n], gbg=Dd['gbg'][t, n], tgt=Dd['rho'][t[:, None], n[:, None] + torch.arange(M, device=dev)],
                         hmom=Dd['mom'][t, hn.clamp_min(0)], hflag=((hn >= 0) & (torch.rand(B, device=dev, generator=gen) > 0.1)).float(), t=t, n=n)
    if with_f: b['f'] = Dd['f'][t.cpu(), (n//Dd['fevery']).cpu()].to(dev).float()
    return b
model = KModel(M, a.feats, a.hist, a.width, 10, a.layers).to(dev); gen = torch.Generator(device=dev).manual_seed(1000 + a.seed)
with torch.no_grad():       # input and output scales from the training set
    b = batch(D, 4096, gen); x, aa, base = model.inputs(b['mom'], b['ball'], b['gbg'], b['hmom'], b['hflag']); model.xs.copy_(x.std((0, 2, 3)).clamp_min(1e-3))
    z = torch.ones(NM, device=dev); z[NM//2] = 0; r = modes_to_grid((b['tgt'] - base)*z, model.G)/aa[:, None, None, None]; model.os.copy_(r.std((0, 2, 3)).clamp_min(1e-3))
fwd = lambda b: model(b['mom'], b['ball'], b['gbg'], b['hmom'], b['hflag'])
@torch.no_grad()
def validate():
    model.eval(); g = torch.Generator(device=dev).manual_seed(7); fe, ee, fz = [], [], []
    for _ in range(8):
        b = batch(V, 256, g); fe.append(field_err2(fwd(b), b['tgt']).sqrt()); fz.append(field_err2(b['ball'][:, :1].expand(-1, M, -1), b['tgt']).sqrt())
    for _ in range(8):
        b = batch(V, 16, g, True); ee.append(e2e_terms(b['f'], fwd(b), b['tgt'], rand_points(16, a.npts, dev, g))[1].sqrt())
    model.train(); fe, ee, fz = torch.cat(fe), torch.cat(ee), torch.cat(fz)
    return dict(field_err_mean=float(fe.mean()), field_err_median=float(fe.median()), f_err_mean=float(ee.mean()), f_err_median=float(ee.median()), frozen_field_err_mean=float(fz.mean()))
log = dict(args=vars(a), ntrain=T, params=sum(q.numel() for q in model.parameters()), hist=[]); t0 = time.time()
def stage(iters, lr, e2e, tag):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=iters, pct_start=0.05)
    for it in range(1, iters+1):
        b = batch(D, a.bs, gen); b = augment(b, int(torch.randint(0, 8, (1,)))) if a.aug else b
        ls = field_err2(fwd(b), b['tgt']).add(1e-12).sqrt().mean(); loss = ls; le = torch.zeros(())
        if e2e:
            b2 = batch(D, a.bs2, gen, True); rp = fwd(b2); le = e2e_terms(b2['f'], rp, b2['tgt'], rand_points(a.bs2, a.npts, dev, gen))[0].add(1e-12).sqrt().mean()
            loss = ls + a.lam*le
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
        if it % 1000 == 0 or it == iters:
            rec = dict(stage=tag, it=it, sup=float(ls.detach()), e2e=float(le.detach()), sec=round(time.time()-t0), **validate()); log['hist'].append(rec); print(json.dumps(rec), flush=True)
    torch.save(dict(cfg=model.cfg, state=model.state_dict(), args=vars(a)), f'{R}/models/{a.name}_{tag}.pt'); log[f'final_{tag}'] = log['hist'][-1]; json.dump(log, open(f'{R}/train_{a.name}.json', 'w'))
stage(a.iters1, a.lr, False, 'sup')
if a.iters2 > 0: stage(a.iters2, a.lr2, True, 'e2e')
