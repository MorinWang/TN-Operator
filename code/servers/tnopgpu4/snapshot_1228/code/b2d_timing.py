"""How long one step takes, stated fairly (question of the coordinator, 12-20).
The consolidated table times a rollout with batch 1 after one warm-up step, on a card that other jobs were using.
Here every model is timed with warm cuDNN/FFT plans (5 warm-up steps), 20 steps, median of 5 repeats, with batch 1 and
batch 8, at 256^2 and 1024^2, and the solver is timed for several step counts together with its one-step error, because
its default (K=8 stages, each with 2*sub RK4 steps, sub>=2) takes more RK4 steps than the CFL limit asks for.
RK4 steps per operator step = K * 2 * sub, sub = max(sub0, ceil(dt/(2K) * (max|u|+max|v|) / (0.4*dx_coarse))).
Each RK4 step has 4 right-hand sides with 5 FFTs on the coarse grid, so the solver is hundreds of very small GPU calls.
usage: python b2d_timing.py --tag timing   (writes results/b2d/TAG.json; 'others_on_card_MiB' says how busy the card was)"""
import argparse, json, math, subprocess, time, numpy as np, torch
torch.set_num_threads(1); torch.backends.cudnn.benchmark = True
from common import load_frames, rel_l2
from models import CoarseSolverMap, FlowMapNO
from b2d_models import build_model, CoarseSolverPad
p = argparse.ArgumentParser(); p.add_argument('--tag', default='timing'); p.add_argument('--graph', action='store_true', help='also time each map captured in a CUDA graph (solvers with their step count fixed to the measured one)'); p.add_argument('--models', nargs='*', default=None, help='time only these trained models (with the operator and the default 64^2 solver for reference)'); p.add_argument('--out', default='/root/tnop/results/b2d'); a = p.parse_args(); dev = 'cuda'; R = a.out
def trained(name, dt):
    lg = json.load(open(f'{R}/{name}.json')); net = build_model(lg['args'], dt); net.load_state_dict(torch.load(f'{R}/{name}.pt', map_location='cpu')); return net.to(dev).eval()
def used():
    try: return int(subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits', '-i', '2'], capture_output=True, text=True).stdout.split()[0])
    except Exception: return -1
def clock(fn, w, reps=5, n=20):
    for _ in range(5): fn(w)
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(n): fn(w)
        torch.cuda.synchronize(); ts.append((time.time()-t0)/n*1e3)
    return float(np.median(ts)), float(np.min(ts))
out = dict(method='5 warm-up steps, 20 timed steps, median (and minimum) of 5 repeats, torch.cuda.synchronize around the timed block, cudnn.benchmark on', rows=[])
with torch.no_grad():
    for test in ('N256_test', 'N1024_test'):
        meta = json.load(open(f'/root/tnop/data/decay/{test}/meta.json')); nu, dt, N = meta['nu'], meta['dt_save']*2, meta['N']
        sub64 = None; x = torch.tensor(load_frames(f'/root/tnop/data/decay/{test}', 2, 8)).to(dev); nuv = lambda w: torch.full((w.shape[0],), nu, device=dev)
        cases = [('operator lag_Nc64_K4_s0', lambda: trained('lag_Nc64_K4_s0', dt), None), ('frozen flow', lambda: FlowMapNO(dt, 64, 4, learn=False).to(dev).eval(), None)]
        for nm in ('fnoS_s0', 'unet_s0', 'fnoL_s0'):
            try: json.load(open(f'{R}/{nm}.json')); cases.append((nm, (lambda nm=nm: trained(nm, dt)), None))
            except FileNotFoundError: pass
        for Nc in (32, 64, 128): cases.append((f'solver {Nc}, default K=8 sub0=2', (lambda Nc=Nc: CoarseSolverMap(dt, Nc, 8, 2).to(dev).eval()), (Nc, 8, 2)))
        for K, sub in ((4, 1), (2, 1), (1, 1)): cases.append((f'solver 64, K={K} sub0={sub}', (lambda K=K, sub=sub: CoarseSolverMap(dt, 64, K, sub).to(dev).eval()), (64, K, sub)))
        cases.append(('solver 64 padded, default', lambda: CoarseSolverPad(dt, 64, 8, 2).to(dev).eval(), (64, 8, 2)))
        if a.models: cases = cases[:1] + [(f'solver 64, default K=8 sub0=2', (lambda: CoarseSolverMap(dt, 64, 8, 2).to(dev).eval()), (64, 8, 2))] + [(nm, (lambda nm=nm: trained(nm, dt)), None) for nm in a.models]
        for name, mk, sol in cases:
            try:
                net = mk(); r = dict(test=test, N=N, model=name)
                if sol:
                    Nc, K, sub0 = sol; wh, kx, ky, k2, k2i = net.coarse(x[:1, 0]); um = 1e-3 + float(torch.fft.ifft2(1j*ky*wh*k2i).real.abs().max() + torch.fft.ifft2(1j*kx*wh*k2i).real.abs().max())
                    sub = max(sub0, int(math.ceil(dt/(2*K)*um/(0.4*2*math.pi/Nc)))); r.update(Nc=Nc, K=K, sub=sub, rk4_steps=K*2*sub, rhs_evaluations=K*2*sub*4)
                r['one_step_err'] = float(torch.cat([rel_l2(net(x[i:i+1, j], nuv(x[i:i+1, j])), x[i:i+1, j+1]) for i in range(4) for j in (0, 5, 10, 15)]).mean())
                for B in (1, 8):
                    w = x[:B, 0].contiguous(); med, mn = clock(lambda w: net(w, nuv(w)), w); r[f'ms_batch{B}'] = med; r[f'ms_batch{B}_min'] = mn; r[f'ms_per_field_batch{B}'] = med/B
                if sol and sol == (64, 8, 2): sub64 = r['sub']
                if a.graph:
                    import models as M_, b2d_models as BM_
                    fs = r['sub'] if sol else (sub64 if 'hyb' in name else None); M_.FIXED_SUB = BM_.FIXED_SUB = fs
                    try:
                        for B in (1, 8):
                            w = x[:B, 0].contiguous().clone(); nb = nuv(w); ref = net(w, nb)
                            st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
                            with torch.cuda.stream(st):
                                for _ in range(3): net(w, nb)
                            torch.cuda.current_stream().wait_stream(st); g = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g): yo = net(w, nb)
                            g.replay(); torch.cuda.synchronize(); r[f'graph_maxdiff_batch{B}'] = float((yo - ref).abs().max()/ref.abs().max())
                            med, mn = clock(lambda w: g.replay(), w); r[f'graph_ms_batch{B}'] = med; r[f'graph_ms_per_field_batch{B}'] = med/B; del g
                        print(f"{test} {name:34s} CUDA graph: batch 1 {r['graph_ms_batch1']:7.2f} ms, batch 8 {r['graph_ms_batch8']:7.2f} ms (diff {r['graph_maxdiff_batch1']:.1e})", flush=True)
                    except Exception as e: r['graph_error'] = str(e)[:300]; print(test, name, 'graph failed:', str(e)[:120], flush=True)
                    M_.FIXED_SUB = BM_.FIXED_SUB = None
                r['others_on_card_MiB'] = used(); out['rows'].append(r)
                print(f"{test} {name:34s} err {100*r['one_step_err']:.3f}%  batch 1: {r['ms_batch1']:7.1f} ms  batch 8: {r['ms_batch8']:7.1f} ms ({r['ms_per_field_batch8']:.1f} per field)" + (f"  RK4 steps {r['rk4_steps']}" if sol else ''), flush=True)
            except torch.cuda.OutOfMemoryError:
                out['rows'].append(dict(test=test, N=N, model=name, oom=True)); print(test, name, 'out of memory', flush=True)
            del net; torch.cuda.empty_cache(); json.dump(out, open(f'{R}/{a.tag}.json', 'w'), indent=1)
        del x
