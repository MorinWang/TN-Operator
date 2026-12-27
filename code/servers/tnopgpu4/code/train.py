"""Train FlowMapNO or EulerFNO on decaying-turbulence pairs (w_t -> w_{t+dt}) at one resolution.
usage: python train.py --model lag|fno --name NAME [--stride 2] [--epochs 60] [--unroll 1] ..."""
import argparse, json, time, numpy as np, torch
from common import load_frames, rel_l2
from models import FlowMapNO, EulerFNO
p = argparse.ArgumentParser()
p.add_argument('--model', required=True); p.add_argument('--name', required=True)
p.add_argument('--train', default='/root/tnop/data/decay/N256_train'); p.add_argument('--val', default='/root/tnop/data/decay/N256_val')
p.add_argument('--stride', type=int, default=2); p.add_argument('--epochs', type=int, default=60); p.add_argument('--bs', type=int, default=16)
p.add_argument('--lr', type=float, default=1e-3); p.add_argument('--unroll', type=int, default=1); p.add_argument('--ntrain', type=int, default=None)
p.add_argument('--Nc', type=int, default=64); p.add_argument('--K', type=int, default=4); p.add_argument('--width', type=int, default=None)
p.add_argument('--modes', type=int, default=None); p.add_argument('--log_every', type=int, default=5); p.add_argument('--seed', type=int, default=0); p.add_argument('--init', default=None)
a = p.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); dev = 'cuda'
meta = json.load(open(f'{a.train}/meta.json')); nu = meta['nu']; dt = meta['dt_save']*a.stride
tr = torch.tensor(load_frames(a.train, a.stride, a.ntrain)).to(dev); va = torch.tensor(load_frames(a.val, a.stride)).to(dev)
forcing = meta.get('forcing'); wscale = float(tr.std()) if forcing else 1.0
if a.model == 'lag': net = FlowMapNO(dt, a.Nc, a.K, a.width or 32, a.modes or 16, forcing=forcing, wscale=wscale)
else: net = EulerFNO(a.width or 48, a.modes or 32)
net = net.to(dev)
if a.init: net.load_state_dict(torch.load(a.init))
npar = sum(q.numel() for q in net.parameters())
T = tr.shape[1]; idx = [(i, j) for i in range(tr.shape[0]) for j in range(T-a.unroll)]
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
steps = a.epochs*(len(idx)//a.bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
def run(w0, targets):
    loss = 0; w = w0; nuv = torch.full((w0.shape[0],), nu, device=dev)
    for t in targets: w = net(w, nuv); loss = loss + rel_l2(w, t).mean()
    return loss/len(targets)
@torch.no_grad()
def validate():
    net.eval(); e1 = []; nuv = torch.full((va.shape[0],), nu, device=dev)
    for j in range(T-1): e1.append(rel_l2(net(va[:, j], nuv), va[:, j+1]).mean().item())
    w = va[:, 0]; er = []
    for j in range(1, T): w = net(w, nuv); er.append(rel_l2(w, va[:, j]).mean().item())
    net.train(); return float(np.mean(e1)), er
log = dict(args=vars(a), params=npar, nu=nu, dt=dt, forcing=forcing, wscale=wscale, hist=[]); t0 = time.time(); ep0 = 0
import os
CK = f'/root/tnop/results/{a.name}.ckpt'
if os.path.exists(CK):
    ck = torch.load(CK); net.load_state_dict(ck['net']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); log = ck['log']; ep0 = ck['ep']
    print(f'resumed from epoch {ep0}', flush=True)
print(f'{a.name}: {npar/1e6:.2f}M params, {len(idx)} samples, dt={dt}, nu={nu}', flush=True)
if ep0 == 0:
  e1, er = validate(); print(f'ep 0 val one-step {e1:.4f} rollout[4,8,16] {er[3]:.3f} {er[7]:.3f} {er[-1]:.3f}', flush=True)
  log['hist'].append(dict(ep=0, val=e1, roll=er))
for ep in range(ep0+1, a.epochs+1):
    perm = np.random.permutation(len(idx)); tl = 0; nb = 0
    for b in range(0, len(perm)-a.bs+1, a.bs):
        ij = [idx[q] for q in perm[b:b+a.bs]]; ii = torch.tensor([q[0] for q in ij], device=dev); jj = torch.tensor([q[1] for q in ij], device=dev)
        loss = run(tr[ii, jj], [tr[ii, jj+s] for s in range(1, a.unroll+1)])
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        tl += loss.item(); nb += 1
    if ep % a.log_every == 0 or ep == a.epochs:
        e1, er = validate(); log['hist'].append(dict(ep=ep, train=tl/nb, val=e1, roll=er, time=time.time()-t0))
        print(f'ep {ep} train {tl/nb:.4f} val one-step {e1:.4f} rollout[4,8,16] {er[3]:.3f} {er[7]:.3f} {er[-1]:.3f} [{time.time()-t0:.0f}s]', flush=True)
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), log=log, ep=ep), CK)
torch.save(net.state_dict(), f'/root/tnop/results/{a.name}.pt'); json.dump(log, open(f'/root/tnop/results/{a.name}.json', 'w'))
