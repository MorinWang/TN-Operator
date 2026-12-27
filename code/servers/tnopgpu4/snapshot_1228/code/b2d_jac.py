"""Area preservation of the flow maps: statistics of the Jacobian determinant of the backward map of one step
(departure points on a 1024^2 grid, central differences), on the 256^2 decaying test flows.
An exact incompressible flow map has determinant 1 everywhere.
usage: python b2d_jac.py --models lag_Nc64_K4_s0 lag_Nc64_K4_vel_s0 lag_Nc64_K4_disp_s0 coarse64 lag0"""
import argparse, json, os, numpy as np, torch
torch.set_num_threads(1)
from common import load_frames
from models import FlowMapNO, CoarseSolverMap
from b2d_models import build_model, departure_points, jacobian_det, CoarseSolverPad
p = argparse.ArgumentParser(); p.add_argument('--models', nargs='+', required=True); p.add_argument('--test', default='/root/tnop/data/decay/N256_test')
p.add_argument('--stride', type=int, default=2); p.add_argument('--M', type=int, default=1024); p.add_argument('--out', default='/root/tnop/results/b2d'); p.add_argument('--tag', default='jac')
a = p.parse_args(); dev = 'cuda'; R = a.out; meta = json.load(open(f'{a.test}/meta.json')); nu = meta['nu']; dt = meta['dt_save']*a.stride
data = torch.tensor(load_frames(a.test, a.stride)).to(dev); F = f'{R}/{a.tag}.json'; out = json.load(open(F)) if os.path.exists(F) else {}
def build(name):
    if name.startswith('lag0'): return FlowMapNO(dt, 64, 4, learn=False).to(dev).eval()
    if name.startswith('coarse'): return (CoarseSolverPad(dt, int(name[6:-1])) if name.endswith('p') else CoarseSolverMap(dt, int(name[6:]))).to(dev).eval()
    lg = json.load(open(f'{R}/{name}.json')); net = build_model(lg['args'], dt); net.load_state_dict(torch.load(f'{R}/{name}.pt', map_location='cpu')); return net.to(dev).eval()
with torch.no_grad():
    for m in a.models:
        if m in out: continue
        net = build(m); r = dict(mean=[], std=[], mean_abs_dev=[], max_abs_dev=[], q001=[], q999=[])
        for i in range(data.shape[0]):
            for j in range(0, data.shape[1]-1, 4):
                d = jacobian_det(departure_points(net, data[i:i+1, j], torch.full((1,), nu, device=dev), a.M))[0].double(); q = torch.quantile(d.reshape(-1)[::7], torch.tensor([0.001, 0.999], device=dev, dtype=torch.float64))
                r['mean'].append(float(d.mean())); r['std'].append(float(d.std())); r['mean_abs_dev'].append(float((d-1).abs().mean())); r['max_abs_dev'].append(float((d-1).abs().max()))
                r['q001'].append(float(q[0])); r['q999'].append(float(q[1]))
        out[m] = dict({k: float(np.mean(v)) for k, v in r.items()}, max_abs_dev_worst=float(np.max(r['max_abs_dev'])), n=len(r['mean']))
        print(m, {k: round(v, 5) for k, v in out[m].items()}, flush=True); json.dump(out, open(F, 'w'), indent=1)
