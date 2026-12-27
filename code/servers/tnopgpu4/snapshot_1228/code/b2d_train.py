"""Training for the b2d work stream: same optimiser and loss as train.py (AdamW, one-cycle, relative L2, clip 1), with
  several training sets of different resolution and viscosity in one run (--train A B C; every batch from one set)
  mixed-resolution training by spectral resampling of each batch (--mixres 128 256 512)
  models lag | hyb (coarse solver + learned correction) | fno | unet | fnoup (coarse-grid FNO, trained on the truncated fields)
  ablation switches of the flow-map operator (--split, --head, --Nc, --K)
  a fixed number of gradient steps (--steps) so that runs with different amounts of data have the same budget
  --chunks / --max_pix: a batch is processed in pieces with accumulated gradients (same update, less GPU memory)
  --allpairs: every frame is a start frame (pairs j -> j+stride), used for the step-length scan
usage: python b2d_train.py --model lag --name lag_Nc64_K4_s0 --seed 0"""
import argparse, json, math, os, time, numpy as np, torch
torch.set_num_threads(1)
from common import load_frames, rel_l2, resample
from b2d_models import build_model, count_params
p = argparse.ArgumentParser()
p.add_argument('--model', required=True); p.add_argument('--name', required=True)
p.add_argument('--train', nargs='+', default=['/root/tnop/data/decay/N256_train']); p.add_argument('--val', nargs='+', default=None)
p.add_argument('--holdout', type=int, default=4, help='without --val: the last trajectories of every training set are held out for validation')
p.add_argument('--stride', type=int, default=2); p.add_argument('--epochs', type=int, default=60); p.add_argument('--steps', type=int, default=None)
p.add_argument('--bs', type=int, default=16); p.add_argument('--lr', type=float, default=1e-3); p.add_argument('--unroll', type=int, default=1)
p.add_argument('--ntrain', type=int, default=None); p.add_argument('--Nc', type=int, default=64); p.add_argument('--K', type=int, default=4)
p.add_argument('--width', type=int, default=None); p.add_argument('--modes', type=int, default=None); p.add_argument('--seed', type=int, default=0)
p.add_argument('--split', default='strang'); p.add_argument('--head', default='stream'); p.add_argument('--mixres', type=int, nargs='+', default=None)
p.add_argument('--allpairs', action='store_true'); p.add_argument('--nlog', type=int, default=12); p.add_argument('--out', default='/root/tnop/results/b2d')
p.add_argument('--roll', type=int, default=16); p.add_argument('--pathf', action='store_true', help='forced flow: forcing integrated along the K-stage path'); p.add_argument('--chunks', type=int, default=1); p.add_argument('--eddy', action='store_true', help='hyb: solver with the fitted eddy damping (eddy_tune.json)'); p.add_argument('--aug_shift', action='store_true'); p.add_argument('--max_pix', type=float, default=None); p.add_argument('--nopad', action='store_true', help='hyb: 2/3 rule instead of the padding rule'); p.add_argument('--gpu_data_GB', type=float, default=4.0)
a = p.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); dev = 'cuda'; os.makedirs(a.out, exist_ok=True)
if os.path.exists(f'{a.out}/{a.name}.json') and os.path.exists(f'{a.out}/{a.name}.pt'): print(f'{a.name}: already done'); raise SystemExit
torch.backends.cudnn.benchmark = True
ld = 1 if a.allpairs else a.stride; fs = a.stride if a.allpairs else 1       # stride at loading; frame step between input and target
sets, vals = [], []
for d in a.train:
    m = json.load(open(f'{d}/meta.json')); x = load_frames(d, ld, a.ntrain if a.val else None)
    if a.val is None:
        vals.append(dict(dir=d, N=m['N'], nu=m['nu'], x=torch.tensor(x[-a.holdout:]))); x = x[:-a.holdout][:a.ntrain]
    sets.append(dict(dir=d, N=m['N'], nu=m['nu'], dt=m['dt_save']*a.stride, forcing=m.get('forcing'), x=torch.tensor(x)))
for d in (a.val or []):
    m = json.load(open(f'{d}/meta.json')); vals.append(dict(dir=d, N=m['N'], nu=m['nu'], x=torch.tensor(load_frames(d, ld))))
dt = sets[0]['dt']; forcing = sets[0]['forcing']; assert all(abs(s['dt']-dt) < 1e-12 for s in sets)
wscale = float(torch.cat([s['x'].reshape(-1)[::97] for s in sets]).std()) if forcing else 1.0
if a.model == 'fnoup':                                                      # the coarse operator is trained on the truncated fields
    for s in sets: s['x'] = torch.cat([resample(s['x'][i:i+1].to(dev), a.Nc).cpu() for i in range(s['x'].shape[0])])
on_gpu = sum(s['x'].numel() for s in sets)*4/2**30 < a.gpu_data_GB
for s in sets: s['x'] = s['x'].to(dev) if on_gpu else s['x'].pin_memory()
a.eddy_c = a.eddy_p = None
if a.eddy: q = json.load(open(f'{a.out}/eddy_tune.json'))[('kolmo_f' if forcing and a.pathf else 'kolmo' if forcing else 'decay') + f'/{a.Nc}']; a.eddy_c, a.eddy_p = q['c'], q['p']
net = build_model(vars(a), dt, forcing, wscale).to(dev); npar, nreal = count_params(net)
cache = a.model == 'hyb' and a.unroll == 1 and not a.mixres
if cache:                                                                   # the solver part of the hybrid has nothing to train: run it once per sample
    with torch.no_grad():
        for s in sets:
            x = s['x']; nt, nj = x.shape[0], x.shape[1]-fs; P = torch.empty(nt, nj, a.K, a.Nc, a.Nc, dtype=torch.cfloat)
            for i in range(nt):
                for j0 in range(0, nj, 64):
                    w = x[i, j0:min(j0+64, nj)].to(dev); P[i, j0:j0+w.shape[0]] = net.solver_psi(net.coarse(w)[0], torch.full((w.shape[0],), s['nu'], device=dev)).cpu()
            s['psi'] = P.to(dev) if on_gpu and P.numel()*8/2**30 < 1.5 else P.pin_memory()
take = lambda t, i, j: t[i.to(t.device), j.to(t.device)].to(dev, non_blocking=True)
idx = [(k, i, j) for k, s in enumerate(sets) for i in range(s['x'].shape[0]) for j in range(s['x'].shape[1] - fs*a.unroll)]
per_set = [sum(1 for q in idx if q[0] == k) for k in range(len(sets))]; spe = sum(n//a.bs for n in per_set)
steps = a.steps or a.epochs*spe
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
def fwd(w, nu):
    return net.coarse_step(w) if a.model == 'fnoup' else net(w, torch.full((w.shape[0],), nu, device=dev))
def batches():
    out = []
    for k in range(len(sets)):
        q = np.array([n for n, t in enumerate(idx) if t[0] == k]); q = q[np.random.permutation(len(q))]
        out += [q[b:b+a.bs] for b in range(0, len(q)-a.bs+1, a.bs)]
    return [out[i] for i in np.random.permutation(len(out))]
@torch.no_grad()
def validate():
    net.eval(); res = []
    for v in vals:
        x = v['x'].to(dev); T = x.shape[1]; nuv = torch.full((x.shape[0],), v['nu'], device=dev); e1 = []
        for j in range(0, T-fs, max(1, (T-fs)//32)): e1.append(rel_l2(net(x[:, j], nuv), x[:, j+fs]).mean().item())
        w = x[:, 0]; er = []
        for j in range(1, min(a.roll, (T-1)//fs)+1): w = net(w, nuv); er.append(rel_l2(w, x[:, j*fs]).mean().item())
        res.append(dict(dir=v['dir'], one=float(np.mean(e1)), roll=er)); del x
    net.train(); return res
log = dict(args=vars(a), params=npar, params_real=nreal, dt=dt, forcing=forcing, wscale=wscale, steps=steps, steps_per_epoch=spe,
           train_sets=[dict(dir=s['dir'], N=s['N'], nu=s['nu'], ntraj=int(s['x'].shape[0]), samples=n) for s, n in zip(sets, per_set)], hist=[])
print(f'{a.name}: {npar/1e6:.2f}M params ({nreal/1e6:.2f}M real), {len(idx)} samples, {steps} steps ({steps/spe:.1f} epochs), dt={dt}, data on {"gpu" if on_gpu else "cpu"}', flush=True)
best = [float('inf'), 0]
def report(st, tl):
    v = validate(); log['hist'].append(dict(step=st, epoch=st/spe, train=tl, val=v, time=time.time()-t0)); m = float(np.mean([q['one'] for q in v]))
    if m < best[0]: best[:] = [m, st]; torch.save(net.state_dict(), f'{a.out}/{a.name}_best.pt')      # early-stopping copy (NAME@best in the evaluation)
    print(f'step {st} ep {st/spe:.1f} train {tl if tl is not None else 0:.4f} | ' + ' | '.join(f"{os.path.basename(q['dir'])} one {q['one']:.4f} roll[-1] {q['roll'][-1]:.3f}" for q in v) + f' [{time.time()-t0:.0f}s]', flush=True)
t0 = time.time(); report(0, None); st = 0; every = max(1, steps//a.nlog); tl = 0.0; nb = 0
while st < steps:
    for q in batches():
        k = idx[q[0]][0]; s = sets[k]; ii = torch.tensor([idx[n][1] for n in q]); jj = torch.tensor([idx[n][2] for n in q])
        w0 = take(s['x'], ii, jj); tg = [take(s['x'], ii, jj+fs*u) for u in range(1, a.unroll+1)]
        if cache: net.psi_cache = take(s['psi'], ii, jj)
        if a.aug_shift:                                                     # periodic domain: a random translation of the pair is another valid sample
            N = w0.shape[-1]; q = N//a.Nc if cache else 1                   # whole coarse cells keep the cached solver fields valid
            sc = [int(np.random.randint(N//q)), int(np.random.randint(forcing['kf']))*(N//forcing['kf']//q) if forcing else int(np.random.randint(N//q))]   # forcing is periodic in y with period 2pi/kf
            sh = (sc[0]*q, sc[1]*q); w0 = torch.roll(w0, sh, (-2, -1)); tg = [torch.roll(t, sh, (-2, -1)) for t in tg]
            if cache: kc = torch.fft.fftfreq(a.Nc, 1.0/a.Nc, device=dev); net.psi_cache = net.psi_cache*torch.exp(-2j*math.pi*(kc[:, None]*sc[0] + kc[None, :]*sc[1])/a.Nc)   # the cache holds Fourier coefficients
        if a.mixres:
            r = int(np.random.choice(a.mixres))
            if r != w0.shape[-1]: w0 = resample(w0, r); tg = [resample(t, r) for t in tg]
        B = w0.shape[0]; nch = max(a.chunks, math.ceil(B*w0.shape[-1]**2/a.max_pix) if a.max_pix else 1); pc = net.psi_cache if cache else None
        opt.zero_grad(set_to_none=True); lsum = 0.0
        for c in range(nch):                                                # the batch in nch pieces, gradients accumulated: same update, less memory
            sl = slice(c*B//nch, (c+1)*B//nch); w = w0[sl]; loss = 0
            for t in tg:
                if cache: net.psi_cache = pc[sl]
                w = fwd(w, s['nu']); loss = loss + rel_l2(w, t[sl]).mean()
            loss = loss/len(tg)*((sl.stop-sl.start)/B); loss.backward(); lsum += loss.item()
        if cache: net.psi_cache = None
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        tl += lsum; nb += 1; st += 1
        if st % every == 0 or st == steps: report(st, tl/nb); tl = 0.0; nb = 0
        if st == steps: break
log['best'] = dict(val_one=best[0], step=best[1]); log['train_time'] = time.time()-t0; log['steps_per_sec'] = steps/log['train_time']; log['final'] = log['hist'][-1]['val']
torch.save(net.state_dict(), f'{a.out}/{a.name}.pt'); json.dump(log, open(f'{a.out}/{a.name}.json', 'w'))
print(f'{a.name}: done in {log["train_time"]:.0f}s', flush=True)
