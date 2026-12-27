"""Dye front displacement at 4096^2: mean and s.d. over the test flows and the dye shapes (seeds of a learned model are
averaged first; sd_seed is the s.d. over seeds of the flow-and-shape average). Reads dye_N4096*.json, writes table_dye.json."""
import json, glob, os, re, numpy as np
R = '/root/tnop/results/b2d'; out = {}
for f in sorted(glob.glob(f'{R}/dye_N4096*.json')):
    d = json.load(open(f)); flows = sorted(d['flows']); ics = d['args']['ics']; rs = d['rec_steps']
    if not flows: continue
    models = list(d['flows'][flows[0]]['ics'][ics[0]]['shift']); groups = {}
    for m in models: groups.setdefault(re.sub(r'_s\d+$', '', m), []).append(m)
    for g, ms in groups.items():
        x = np.array([[[d['flows'][fl]['ics'][ic]['shift'][m] for ic in ics] for fl in flows] for m in ms])        # (seeds, flows, shapes, steps)
        e = np.array([[[d['flows'][fl]['ics'][ic]['rel_l2'][m] for ic in ics] for fl in flows] for m in ms]); xm = x.mean(0)
        out[g] = dict(n_seed=len(ms), n_flow=len(flows), shapes=ics, rec_steps=rs, shift_mean=xm.mean((0, 1)).tolist(), shift_sd=xm.reshape(-1, xm.shape[-1]).std(0, ddof=1).tolist() if xm[..., 0].size > 1 else None,
                      shift_sd_seed=x.mean((1, 2)).std(0, ddof=1).tolist() if len(ms) > 1 else None, shift_by_shape={ic: dict(mean=xm[:, i].mean(0).tolist(), sd=xm[:, i].std(0, ddof=1).tolist() if len(flows) > 1 else None) for i, ic in enumerate(ics)},
                      rel_l2_mean=e.mean((0, 1, 2)).tolist(), vort_err_end=float(np.mean([[d['flows'][fl]['vort_err_end'][m] for fl in flows] for m in ms])), file=os.path.basename(f))
    out.setdefault('_interface_cells', {})[os.path.basename(f)] = {ic: np.mean([d['flows'][fl]['ics'][ic]['tv'] for fl in flows], 0).tolist() for ic in ics}
json.dump(out, open(f'{R}/table_dye.json', 'w'), indent=1)
print(f"{'model':16s} seeds flows  front displacement (cells) after 4, 8, 12, 16 steps: mean ± s.d. over flows and shapes")
for g, r in out.items():
    if g.startswith('_'): continue
    i = [r['rec_steps'].index(s) for s in (4, 8, 12, 16) if s in r['rec_steps']]
    print(f"{g:16s} {r['n_seed']:5d} {r['n_flow']:5d}  " + '  '.join(f"{r['shift_mean'][k]:6.2f} ± {(r['shift_sd'] or [0]*99)[k]:5.2f}" for k in i))
