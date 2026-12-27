"""Paired comparison on drifting buoys (the buoys are the only test that is independent
of the altimetry product; is the difference between the flow-map operator and the forecasts of the currents significant there,
and does it depend on how far a buoy travels?).
Input: results/ocean/eval_drifter_arrays.npz (ocean_eval.py), the distance to the buoy of every 14-day track for every method
and three training seeds. Differences are means over tracks of drogued buoys of (operator - other) at 14 days, seeds averaged
first, with 95% intervals from 2,000 resamplings of the 166 buoys. Thirds: tracks ordered by the distance the buoy travelled."""
import numpy as np, json, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'ocean'); z = np.load(f'{R}/eval_drifter_arrays.npz', allow_pickle=True)
dr = z['drogued']; ids = z['id_index'][dr]; trav = z['travel'][dr][:, 13]; mean3 = lambda n: np.mean([z[f'e_{n}_s{s}'][dr][:, 13] for s in range(3)], 0)
E = dict(flowmap=mean3('flowmap'), direct=mean3('direct'), ar=mean3('ar'), disp=mean3('disp'), truth=z['e_truth'][dr][:, 13], frozen=z['e_frozen'][dr][:, 13], damped=z['e_damped'][dr][:, 13], disp_plain=z['e_disp_plain_s0'][dr][:, 13])
uid = np.unique(ids); idx = [np.where(ids == u)[0] for u in uid]; rng = np.random.default_rng(0)
def boot(a, b, sel=None, n=2000):
    s = np.array([[(a[i] - b[i])[sel[i]].sum() if sel is not None else (a[i] - b[i]).sum(), sel[i].sum() if sel is not None else len(i)] for i in idx]); d0 = s[:, 0].sum()/s[:, 1].sum()
    bs = [s[j, 0].sum()/max(s[j, 1].sum(), 1) for j in (rng.integers(0, len(s), len(s)) for _ in range(n))]; lo, hi = np.percentile(bs, [2.5, 97.5]); return [float(d0), float(lo), float(hi)]
out = dict(n_tracks=int(dr.sum()), n_buoys=int(len(uid)), seeds=3, mean_km={k: float(v.mean()) for k, v in E.items()}, diff={k: boot(E['flowmap'], E[k]) for k in E if k != 'flowmap'}, thirds=[])
q = np.quantile(trav, [1/3, 2/3]); ter = np.digitize(trav, q)
for t in range(3):
    sel = ter == t; out['thirds'].append(dict(travel_km=float(trav[sel].mean()), n=int(sel.sum()), mean_km={k: float(v[sel].mean()) for k, v in E.items()}, diff={k: boot(E['flowmap'], E[k], sel) for k in ('direct', 'ar', 'disp_plain', 'frozen', 'truth')}))
json.dump(out, open(f'{R}/buoy_paired.json', 'w'), indent=1)
for k, v in out['diff'].items(): print(f'operator - {k:11s} {v[0]:6.1f} km [{v[1]:.1f}, {v[2]:.1f}]')
for t in out['thirds']: print(f"travel {t['travel_km']:.0f} km:", {k: [round(x, 1) for x in v] for k, v in t['diff'].items()})
