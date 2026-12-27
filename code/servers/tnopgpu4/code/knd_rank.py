"""Bond dimensions that the grid solutions need: singular values of every unfolding of the saved dense snapshots, for a list
of layouts. For each tolerance the bonds tt_round would keep and the numbers stored; for each bond cap the truncation error
bound sqrt(sum over cuts of the discarded tail^2) / norm.     usage: knd_rank.py TAG[,TAG...] LAYOUT[,LAYOUT...]"""
import sys, json, glob, math, numpy as np, torch
from knd_vlasov import Layout, to_sites, tt_svd_lay, bonds_for
R = '/root/tnop/results/knd'; EPS = (1e-2, 1e-3, 1e-4, 1e-5); CAPS = (8, 16, 32, 64, 128, 256, 512)
for tag in sys.argv[1].split(','):
    out = dict(tag=tag, eps=EPS, caps=CAPS, steps={}); dt = json.load(open(f'{R}/{tag}.json'))['args']['dt']
    big = json.load(open(f'{R}/{tag}.json'))['grid_points'] > 5e8
    if big and torch.cuda.mem_get_info()[0] < 13e9: print(tag, 'skipped for now: less than 13 GB of GPU memory free', flush=True); continue
    for fn in sorted(glob.glob(f'{R}/snap/{tag}_s*.npy'), key=lambda s: int(s.split('_s')[-1][:-4])):
        n = int(fn.split('_s')[-1][:-4]); rec = dict(t=n*dt)
        for spec in sys.argv[2].split(','):
            f = torch.from_numpy(np.load(fn)).cuda(); D = f.dim(); L = int(round(math.log2(f.shape[0]))); lay = Layout(spec, D//2, L); t = to_sites(f, lay); del f
            torch.cuda.empty_cache(); svs, nrm = tt_svd_lay(t, lay); del t; torch.cuda.empty_cache(); r_ = dict(bonds={}, params={}, cap_err={}, sv_top=[s[:64].tolist() for s in svs] if len(svs) <= 12 else None)
            for e in EPS:
                b = bonds_for(svs, nrm, e); r_['bonds'][str(e)] = b; r_['params'][str(e)] = int(sum((b[k-1] if k else 1)*lay.dl*(b[k] if k < lay.S-1 else 1) for k in range(lay.S)))
            for c in CAPS: r_['cap_err'][str(c)] = float(math.sqrt(sum(float((s[c:]**2).sum()) for s in svs))/nrm)
            rec[spec] = r_; print(tag, n, spec, 'max bond at 1e-2/1e-3/1e-4:', [max(r_['bonds'][str(e)]) for e in EPS[:3]], 'numbers stored at 1e-3:', r_['params']['0.001'], flush=True)
        out['steps'][str(n)] = rec; json.dump(out, open(f'{R}/rank_{tag}.json', 'w'))
