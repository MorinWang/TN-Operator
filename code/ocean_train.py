"""Train one model for the ocean flow-map forecast. Same data, inputs, backbone, optimiser, batch size and number of updates for all methods.
Every `val_every` epochs the model is scored on the validation year (skill of the map positions over frozen currents); the weights of the
best validated epoch are kept.
flowmap : loss = separation (km) between predicted and true map positions, backward and forward, leads 3, 7, 14 days, each divided by its lead,
          on a random subset of the cell centres at every update
disp    : same loss
ar      : mean squared error of the normalised (sla, u, v) fields over an autoregressive rollout of `unroll` days
direct  : mean squared error of the normalised currents of the 14 forecast days (one pass)
usage: python ocean_train.py --method flowmap|ar|direct|disp --name NAME [--seed 0] [--epochs 16] [--kind unet|fno] [--dt 1] [--free 0]"""
import argparse, json, os, time, numpy as np, torch
from ocean_data import Ocean, LEADS, TMAX, H, W, NSTATIC, dist_km, grid
from ocean_models import OceanFlowMap, OceanFlowMapQG, FieldAR, FieldDirect, DispNet, QGCorr, inputs, predict, ar_seq, direct_seq, qgc_seq
p = argparse.ArgumentParser()
p.add_argument('--method', required=True); p.add_argument('--name', required=True); p.add_argument('--seed', type=int, default=0)
p.add_argument('--epochs', type=int, default=16); p.add_argument('--bs', type=int, default=16); p.add_argument('--lr', type=float, default=1e-3)
p.add_argument('--hist', type=int, default=3); p.add_argument('--kind', default='unet'); p.add_argument('--width', type=int, default=32)
p.add_argument('--dt', type=int, default=1); p.add_argument('--free', type=int, default=0); p.add_argument('--base', default='frozen')
p.add_argument('--unroll', type=int, default=4); p.add_argument('--nsub', type=int, default=4); p.add_argument('--val_every', type=int, default=2)
p.add_argument('--stride', type=int, default=2); p.add_argument('--npts', type=int, default=4096); p.add_argument('--ckpt', type=int, default=0)
p.add_argument('--ntrain', type=float, default=1.0); p.add_argument('--regions', default='gulf,kuro'); p.add_argument('--max_steps', type=int, default=0)
a = p.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); dev = 'cuda'; R = os.environ.get('OCEAN_RESULTS', '/root/tnop/results/ocean'); os.makedirs(R, exist_ok=True)
ds = Ocean(a.regions.split(',')); cin = 3*a.hist + NSTATIC
tr = ds.index('train', a.hist, use_dt=bool(a.dt), stride=a.stride); va = ds.index('val', a.hist, clean=True, stride=3)
if a.ntrain < 1: tr = tr[-int(len(tr)*a.ntrain):]          # the most recent part of the training period
if a.method == 'flowmap': net = OceanFlowMap(cin, TMAX, a.kind, a.width, a.nsub, bool(a.free))
elif a.method == 'ar': net = FieldAR(cin, a.hist, a.kind, a.width)
elif a.method == 'direct': net = FieldDirect(cin, a.kind, a.width)
elif a.method == 'qgc': net = QGCorr(cin, a.kind, a.width)
elif a.method == 'flowmap_qg': net = OceanFlowMapQG(cin + 2*TMAX, TMAX, a.kind, a.width, a.nsub, False)
else: net = DispNet(cin, a.kind, a.width, a.base, a.nsub)
net = net.to(dev); npar = sum(q.numel() for q in net.parameters())
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5); spe = len(tr)//a.bs; steps = a.epochs*spe
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)

QGC = None
def qg_cached(idx):
    """QG forecasts of training days from the cache written by `ocean_qg.py cache` (float16, (B,15,2,H,W))"""
    global QGC
    if QGC is None:
        import glob as _g
        QGC = {}
        for f in sorted(_g.glob('/root/tnop/data/ocean/qg_cache/train_p*.json')):
            arr = np.load(f.replace('.json', '.npy'), mmap_mode='r')
            for row, (r, t) in enumerate(json.load(open(f))): QGC[(r, t)] = (arr, row)
    return torch.tensor(np.stack([QGC[(r, t)][0][QGC[(r, t)][1]] for r, t in idx]), device=dev).float()

def map_loss(bwd, fwd, lab, ok):
    tot = 0
    for i, L in enumerate(LEADS):
        for d, P in ((0, bwd[L]), (1, fwd[L])):
            m = ok[:, d, i].float(); tot = tot + (dist_km(P, lab[:, d, i])*m).sum()/m.sum().clamp_min(1)/L
    return tot/6            # km per day of lead

def loss_of(b):
    if a.method == 'ar':
        y = net.rollout(ds.norm(b['x']), b['st'], a.unroll, ckpt=bool(a.ckpt) or a.unroll > 6); e = (y - ds.norm(b['fut'][:, :a.unroll]))**2*b['mask'][:, None]     # ckpt: less memory, same gradients
        return e.sum()/(b['mask'].sum()*3*a.unroll)
    if a.method == 'qgc':
        y = qgc_seq(net, ds, b)[1]; e = (y - b['fut'][:, :, 1:3]/ds.stats['sd_uv'])**2*b['mask'][:, None]
        return e.sum()/(b['mask'].sum()*2*TMAX)
    if a.method == 'direct':
        y = direct_seq(net, ds, b)[1]; e = (y - b['fut'][:, :, 1:3]/ds.stats['sd_uv'])**2*b['mask'][:, None]
        return e.sum()/(b['mask'].sum()*2*TMAX)
    sel = torch.randperm(H*W, device=dev)[:a.npts]; X0 = grid(dev, b['x'].shape[0])[:, sel]            # a random subset of the cell centres
    bwd, fwd = predict(a.method, net, ds, b, X0); return map_loss(bwd, fwd, b['lab'][:, :, :, sel], b['ok'][:, :, :, sel])

@torch.no_grad()
def validate():
    """mean separation (km) on the validation year for [bwd, fwd] x leads, for the model and for frozen currents"""
    net.eval(); E = np.zeros((2, 2, 3)); n = np.zeros((2, 3))
    for i in range(0, len(va), 16):
        b = ds.batch(va[i:i+16], a.hist, dev)
        for mi, meth in enumerate((a.method, 'frozen')):
            bwd, fwd = predict(meth, net, ds, b)
            for li, L in enumerate(LEADS):
                for d, P in ((0, bwd[L]), (1, fwd[L])):
                    m = b['ok'][:, d, li].float(); E[mi, d, li] += float((dist_km(P, b['lab'][:, d, li])*m).sum())
                    if mi == 0: n[d, li] += float(m.sum())
    net.train(); E = E/n; torch.cuda.empty_cache(); return E[0].tolist(), E[1].tolist(), float(np.mean(1 - E[0]/E[1]))      # the card is shared

log = dict(args=vars(a), params=npar, ntrain=len(tr), nval=len(va), hist=[]); t0 = time.time(); ep0 = 0; CK = f'{R}/{a.name}.ckpt'
if os.path.exists(CK):
    ck = torch.load(CK); net.load_state_dict(ck['net']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); log = ck['log']; ep0 = ck['ep']
    print(f'resumed from epoch {ep0}', flush=True)
print(f'{a.name}: {a.method} {npar/1e6:.2f}M params, {len(tr)} train samples, {len(va)} val samples, {spe} steps/epoch', flush=True)
if ep0 == 0:
    e, e0, sk = validate(); log['hist'].append(dict(ep=0, val=e, frozen=e0, skill=sk)); print(f'ep 0 val km bwd {e[0]} fwd {e[1]} | frozen bwd {e0[0]} fwd {e0[1]} | skill {sk:.4f}', flush=True)
step = 0
for ep in range(ep0+1, a.epochs+1):
    perm = np.random.permutation(len(tr)); tl = 0; nb = 0
    for i in range(0, spe*a.bs, a.bs):
        bi = [tr[q] for q in perm[i:i+a.bs]]; b = ds.batch(bi, a.hist, dev, future=a.unroll if a.method == 'ar' else (TMAX if a.method in ('direct', 'qgc') else 0), labels=a.method not in ('ar', 'direct', 'qgc'))
        if a.method in ('qgc', 'flowmap_qg'): b['qg'] = qg_cached(bi)
        loss = loss_of(b); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        tl += loss.item(); nb += 1; step += 1
        if step in (20, 100): print(f'  step {step}: {(time.time()-t0)/step:.3f} s/step, loss {tl/nb:.4f}, peak {torch.cuda.max_memory_allocated()/2**30:.1f} GB', flush=True)
        if a.max_steps and step >= a.max_steps: break
    if a.max_steps and step >= a.max_steps: break
    rec = dict(ep=ep, train=tl/nb, time=time.time()-t0)
    if ep % a.val_every == 0 or ep == a.epochs:
        e, e0, sk = validate(); rec.update(val=e, frozen=e0, skill=sk); torch.save(net.state_dict(), f'{R}/{a.name}_ep{ep}.pt')
        print(f'ep {ep} train {tl/nb:.4f} val km bwd {np.round(e[0], 2).tolist()} fwd {np.round(e[1], 2).tolist()} skill {sk:.4f} [{time.time()-t0:.0f}s]', flush=True)
    else: print(f'ep {ep} train {tl/nb:.4f} [{time.time()-t0:.0f}s]', flush=True)
    log['hist'].append(rec); torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), log=log, ep=ep), CK)
if not a.max_steps:
    # the weights kept are those of the validated epoch with the best skill on the validation year (same rule for every method);
    # the weights of the last epoch are kept as NAME_last.pt
    vals = [(h['skill'], h['ep']) for h in log['hist'] if 'skill' in h and h['ep'] > 0 and os.path.exists(f'{R}/{a.name}_ep{h["ep"]}.pt')]; best = max(vals)
    log['best_ep'] = best[1]; log['best_skill'] = best[0]; log['last_skill'] = log['hist'][-1].get('skill')
    os.replace(f'{R}/{a.name}_ep{a.epochs}.pt', f'{R}/{a.name}_last.pt')
    if best[1] == a.epochs: torch.save(net.state_dict(), f'{R}/{a.name}.pt')
    else: os.replace(f'{R}/{a.name}_ep{best[1]}.pt', f'{R}/{a.name}.pt')
    for h in log['hist']:
        if os.path.exists(f'{R}/{a.name}_ep{h["ep"]}.pt'): os.remove(f'{R}/{a.name}_ep{h["ep"]}.pt')
    json.dump(log, open(f'{R}/{a.name}.json', 'w')); os.remove(CK); print(f'kept epoch {best[1]} (validation skill {best[0]:.4f}); last epoch {log["last_skill"]:.4f}', flush=True)
