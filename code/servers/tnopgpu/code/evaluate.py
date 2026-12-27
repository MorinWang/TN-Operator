"""Zero-shot evaluation across resolution and Reynolds number. Models were trained at 256^2 only.
usage: python evaluate.py --tag TAG --models lag=lag_Nc64_K4 fno=fno_w48_m32 lag0 persist --tests N256_test N512_test ...
Per test set and model: one-step relative L2, 16-step rollout (relative L2, correlation, correlation of the
fields low-passed to |k|<32 and |k|<64), enstrophy spectra, time and peak GPU memory per step, snapshots."""
import argparse, json, time, os, numpy as np, torch
from common import load_frames, rel_l2, resample, enstrophy_spectrum
from models import FlowMapNO, EulerFNO, CoarseSolverMap
p = argparse.ArgumentParser()
p.add_argument('--tag', required=True); p.add_argument('--models', nargs='+', required=True); p.add_argument('--tests', nargs='+', required=True)
p.add_argument('--stride', type=int, default=2); p.add_argument('--root', default='/root/tnop/data/decay'); p.add_argument('--max_traj', type=int, default=4)
p.add_argument('--Nc', type=int, default=64); p.add_argument('--K', type=int, default=4); p.add_argument('--snap', type=int, default=1)
a = p.parse_args(); dev = 'cuda'; R = '/root/tnop/results'; os.makedirs(f'{R}/snaps', exist_ok=True)
def corr(x, y):
    x = x - x.mean((-2, -1), keepdim=True); y = y - y.mean((-2, -1), keepdim=True)
    return ((x*y).sum((-2, -1))/torch.sqrt((x*x).sum((-2, -1))*(y*y).sum((-2, -1))))
def build(spec, dt, forcing=None):
    name, _, ck = spec.partition('=')
    if name.startswith('lag0'): return name, FlowMapNO(dt, a.Nc, a.K, learn=False, forcing=forcing).to(dev).eval()
    if name.startswith('persist'): return name, None
    if name.startswith('coarse'): return name, CoarseSolverMap(dt, int(name[6:] or 64), forcing=forcing).to(dev).eval()
    lg = json.load(open(f'{R}/{ck}.json')); cfg = lg['args']
    net = FlowMapNO(dt, cfg['Nc'], cfg['K'], cfg['width'] or 32, cfg['modes'] or 16, forcing=lg.get('forcing'), wscale=lg.get('wscale', 1.0)) if cfg['model'] == 'lag' else EulerFNO(cfg['width'] or 48, cfg['modes'] or 32)
    net.load_state_dict(torch.load(f'{R}/{ck}.pt')); return name, net.to(dev).eval()
out = {}
for test in a.tests:
    meta = json.load(open(f'{a.root}/{test}/meta.json')); N, nu = meta['N'], meta['nu']; dt = meta['dt_save']*a.stride
    data = load_frames(f'{a.root}/{test}', a.stride, a.max_traj, mmap=True); ntraj, T = data.shape[:2]; out[test] = dict(N=N, nu=nu, dt=dt, ntraj=ntraj, models={})
    for spec in a.models:
        name, net = build(spec, dt, meta.get('forcing')); r = dict(one=[], roll_l2=[], roll_corr=[], roll_corr32=[], roll_corr64=[], spec={}, spec_dns={})
        step = (lambda w: w) if net is None else (lambda w: net(w, torch.full((w.shape[0],), nu, device=dev)))
        try:
            with torch.no_grad():
                for i in range(ntraj):
                    tr = torch.tensor(np.ascontiguousarray(data[i])).to(dev)  # (T,N,N)
                    bs = 4 if N <= 512 else 1
                    e = torch.cat([rel_l2(torch.cat([step(tr[j:j+1]) for j in range(b, min(b+bs, T-1))]), tr[b+1:min(b+bs, T-1)+1]) for b in range(0, T-1, bs)])
                    r['one'].append(e.mean().item())
                    w = tr[0:1]; l2, c, c32, c64 = [], [], [], []
                    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
                    for j in range(1, T):
                        w = step(w); g = tr[j:j+1]
                        l2.append(rel_l2(w, g).item()); c.append(corr(w, g).item())
                        c32.append(corr(resample(w, 64), resample(g, 64)).item()); c64.append(corr(resample(w, 128), resample(g, 128)).item())
                        if j in (4, 8, 16) and i == 0:
                            r['spec'][j] = enstrophy_spectrum(w)[0].tolist(); r['spec_dns'][j] = enstrophy_spectrum(g)[0].tolist()
                            if a.snap:
                                c0 = slice(0, min(N, 1024))
                                np.savez_compressed(f'{R}/snaps/{a.tag}_{test}_{name}_s{j}.npz', pred=w[0, c0, c0].cpu().numpy().astype(np.float16),
                                                    dns=g[0, c0, c0].cpu().numpy().astype(np.float16), pred_lo=resample(w, 256)[0].cpu().numpy().astype(np.float16),
                                                    dns_lo=resample(g, 256)[0].cpu().numpy().astype(np.float16))
                    torch.cuda.synchronize()
                    if i == 0: r['sec_per_step'] = (time.time()-t0)/(T-1); r['peak_mem_GB'] = torch.cuda.max_memory_allocated()/2**30
                    r['roll_l2'].append(l2); r['roll_corr'].append(c); r['roll_corr32'].append(c32); r['roll_corr64'].append(c64)
                    del tr, w
            print(f"{test} {name}: one-step {np.mean(r['one']):.4f} | rollout L2 [4,8,16] {np.mean(r['roll_l2'],0)[[3,7,15]].round(3)} | corr(k<32) {np.mean(r['roll_corr32'],0)[[3,7,15]].round(3)} | {r.get('sec_per_step',0):.2f}s/step {r.get('peak_mem_GB',0):.2f}GB", flush=True)
        except torch.cuda.OutOfMemoryError:
            r['oom'] = True; print(f'{test} {name}: OUT OF MEMORY', flush=True); torch.cuda.empty_cache()
        out[test]['models'][name] = r; del net; torch.cuda.empty_cache()
    json.dump(out, open(f'{R}/eval_{a.tag}.json', 'w'))
