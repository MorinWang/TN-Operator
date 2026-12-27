"""Consolidated evaluation of the b2d work stream: every model on every test set, per flow.
Per test set and model: one-step relative L2 (mean over the start frames of a flow), rollout relative L2 at every step,
both also for the fields low-passed to |k|<32, seconds and peak GPU memory per step (batch 1), out-of-memory flags.
models:  NAME            a run trained by b2d_train.py (results/b2d/NAME.json + .pt)
         NAME@keep       a fnoup run with the modes beyond the coarse grid copied from the input
         NAME@best       the checkpoint with the lowest validation error (early stopping) instead of the last one
         coarse64, coarse64p   pseudo-spectral solver on the coarse grid (2/3 rule; p = 3/2 padding rule)
         coarse64e             padded solver with the fitted eddy damping (classical closure, b2d_tune_eddy.py)
         coarse64pf, coarse64ef   forced flow: the same two with the forcing integrated along the K-stage path
         lag0 or lag0_Nc32     frozen coarse velocity (no learning);  persist = no change
The output file is updated after every model, and finished (test, model) pairs are skipped on restart.
usage: python b2d_eval.py --tag decay --tests N256_test N512_test --models lag_Nc64_K4_s0 coarse64 lag0 persist"""
import argparse, gc, json, os, time, numpy as np, torch
torch.set_num_threads(1)
from common import load_frames, rel_l2, resample
from models import FlowMapNO, CoarseSolverMap
from b2d_models import build_model, CoarseSolverPad, CoarseSolverEddy, CoarseSolverPadF, CoarseSolverEddyF, count_params
p = argparse.ArgumentParser()
p.add_argument('--tag', required=True); p.add_argument('--models', nargs='+', required=True); p.add_argument('--tests', nargs='+', required=True)
p.add_argument('--stride', type=int, default=2); p.add_argument('--root', default='/root/tnop/data/decay'); p.add_argument('--max_traj', type=int, default=8)
p.add_argument('--roll', type=int, default=16); p.add_argument('--out', default='/root/tnop/results/b2d'); p.add_argument('--redo', action='store_true'); p.add_argument('--retry_oom', action='store_true')
p.add_argument('--lp', type=int, default=64, help='grid of the low-pass comparison (64 keeps |k|<32)'); p.add_argument('--one_every', type=int, default=1, help='one-step error from every k-th start frame only')
a = p.parse_args(); dev = 'cuda'; R = a.out; F = f'{R}/eval_{a.tag}.json'
def build(spec, dt, forcing):
    name, _, opt = spec.partition('@')
    if name == 'persist': return None, 0
    if name.startswith('lag0'): return FlowMapNO(dt, int(name.split('_Nc')[1]) if '_Nc' in name else 64, 4, learn=False, forcing=forcing).to(dev).eval(), 0
    if name.startswith('coarse') and name.endswith('pf'): return CoarseSolverPadF(dt, int(name[6:-2]), forcing=forcing).to(dev).eval(), 0      # padded, forcing integrated along the path
    if name.startswith('coarse') and name.endswith('ef'):
        q = json.load(open(f'{R}/eddy_tune.json'))[('kolmo_f' if forcing else 'decay') + '/' + name[6:-2]]; return CoarseSolverEddyF(dt, int(name[6:-2]), q['c'], q['p'], forcing=forcing).to(dev).eval(), 2
    if name.startswith('coarse') and name.endswith('e'):                   # padded solver + fitted eddy damping (b2d_tune_eddy.py)
        q = json.load(open(f'{R}/eddy_tune.json'))[('kolmo' if forcing else 'decay') + '/' + name[6:-1]]; return CoarseSolverEddy(dt, int(name[6:-1]), q['c'], q['p'], forcing=forcing).to(dev).eval(), 2
    if name.startswith('coarse'):
        return (CoarseSolverPad(dt, int(name[6:-1]), forcing=forcing) if name.endswith('p') else CoarseSolverMap(dt, int(name[6:]), forcing=forcing)).to(dev).eval(), 0
    lg = json.load(open(f'{R}/{name}.json')); net = build_model(lg['args'], dt, lg.get('forcing'), lg.get('wscale', 1.0))
    net.load_state_dict(torch.load(f'{R}/{name}_best.pt' if opt == 'best' else f'{R}/{name}.pt', map_location='cpu'))
    if opt and opt != 'best': net.hi = opt
    return net.to(dev).eval(), lg['params']
out = json.load(open(F)) if os.path.exists(F) else {}
for test in a.tests:
    if not os.path.exists(f'{a.root}/{test}/meta.json'): print(f'{test}: no data, skipped', flush=True); continue
    meta = json.load(open(f'{a.root}/{test}/meta.json')); N, nu = meta['N'], meta['nu']; dt = meta['dt_save']*a.stride
    data = load_frames(f'{a.root}/{test}', a.stride, a.max_traj, mmap=True); ntraj, T = data.shape[:2]; nr = min(a.roll, T-1)
    o = out.setdefault(test, dict(N=N, nu=nu, dt=dt, ntraj=ntraj, models={})); o.update(ntraj=ntraj)
    lp = lambda x: resample(x, a.lp) if N > a.lp else x
    def evaluate(spec):
        r = dict(one=[], one_lp=[], roll=[], roll_lp=[]); net, r['params'] = build(spec, dt, meta.get('forcing'))
        step = (lambda w: w) if net is None else (lambda w: net(w, torch.full((w.shape[0],), nu, device=dev)))
        with torch.no_grad():
            for i in range(ntraj):
                tr = torch.tensor(np.ascontiguousarray(data[i])).to(dev); bs = 8 if N <= 256 else (4 if N <= 512 else 1); e, el = [], []
                js = torch.arange(0, T-1, a.one_every, device=dev)
                for b in range(0, len(js), bs):
                    q = js[b:b+bs]; pr = step(tr[q]); g = tr[q+1]; e.append(rel_l2(pr, g)); el.append(rel_l2(lp(pr), lp(g))); del pr
                r['one'].append(torch.cat(e).mean().item()); r['one_lp'].append(torch.cat(el).mean().item())
                if i == 0:                                                    # timing: one warm-up step, then nr steps without metrics
                    w = step(tr[0:1]); w = tr[0:1]; torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
                    for j in range(nr): w = step(w)
                    torch.cuda.synchronize(); r['sec_per_step'] = (time.time()-t0)/nr; r['peak_mem_GB'] = torch.cuda.max_memory_allocated()/2**30
                w = tr[0:1]; l2, l2lp = [], []
                for j in range(1, nr+1):
                    w = step(w); g = tr[j:j+1]; l2.append(rel_l2(w, g).item()); l2lp.append(rel_l2(lp(w), lp(g)).item())
                r['roll'].append(l2); r['roll_lp'].append(l2lp); del tr, w
        return r
    for spec in a.models:
        old = o['models'].get(spec)
        if old is not None and not a.redo and (len(old.get('one', [])) == ntraj or (old.get('oom') and old.get('free_GB_after_release', 99) >= 20 and not a.retry_oom)): continue   # out of memory on a shared card is always tried again
        try:
            r = evaluate(spec)
            print(f"{test} {spec}: one-step {np.mean(r['one']):.4f} (low-pass {np.mean(r['one_lp']):.4f}) | rollout[4,8,{nr}] {np.mean(r['roll'], 0)[[3, 7, nr-1]].round(4)} | "
                  f"{r['sec_per_step']*1e3:.1f} ms/step {r['peak_mem_GB']:.2f} GB", flush=True)
        except torch.cuda.OutOfMemoryError:
            r = dict(oom=True)
        except FileNotFoundError:
            print(f'{test} {spec}: run not found, skipped', flush=True); continue
        gc.collect(); torch.cuda.empty_cache()
        if r.get('oom'):
            r['free_GB_after_release'] = torch.cuda.mem_get_info()[0]/2**30; print(f'{test} {spec}: OUT OF MEMORY (free on the card after release {r["free_GB_after_release"]:.1f} GB)', flush=True)
        o['models'][spec] = r; json.dump(out, open(F + '.tmp', 'w')); os.replace(F + '.tmp', F)
