"""Collects the evaluation files of the b2d stream into tables with mean and s.d. over seeds and flows.
Runs whose names differ only by the seed suffix _s<k> form one row. For every row and test set:
  mean        over seeds and flows
  sd          over all (seed, flow) values
  sd_seed     s.d. over seeds of the flow-averaged value (0 for the rows without learning)
  sd_flow     s.d. over flows of the seed-averaged value
for the one-step error, the rollout error after 4, 8 and the last step, the same for the fields low-passed to |k|<32,
plus milliseconds and peak GPU memory per step and the out-of-memory flags. A row without 'one' ran out of memory on
the 24 GB card with nothing else on it; a model that ran out of memory only because the card was shared is listed under
'pending' and gets no row until it is repeated on the quiet card.
usage: python b2d_table.py eval_decay [eval_decay_hi ...] --name table_decay"""
import argparse, json, os, re, numpy as np
p = argparse.ArgumentParser(); p.add_argument('evals', nargs='+'); p.add_argument('--name', required=True); p.add_argument('--out', default='/root/tnop/results/b2d')
a = p.parse_args(); R = a.out; tab = {}
def stats(x):   # x (seeds, flows)
    x = np.asarray(x, float); return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)) if x.size > 1 else 0.0, sd_seed=float(x.mean(1).std(ddof=1)) if x.shape[0] > 1 else 0.0,
                                          sd_flow=float(x.mean(0).std(ddof=1)) if x.shape[1] > 1 else 0.0, n_seed=int(x.shape[0]), n_flow=int(x.shape[1]))
for ev in a.evals:
    f = f'{R}/{ev}.json'
    if not os.path.exists(f): continue
    for test, o in json.load(open(f)).items():
        t = tab.setdefault(test, dict(N=o['N'], nu=o['nu'], dt=o['dt'], ntraj=o['ntraj'], rows={})); groups = {}
        for spec, r in o['models'].items(): groups.setdefault(re.sub(r'_s\d+(?=$|@)', '', spec), []).append((spec, r))
        for gname, runs in groups.items():
            ok = [r for _, r in runs if not r.get('oom')]
            real = sum(1 for _, r in runs if r.get('oom') and r.get('free_GB_after_release', 99) >= 20)      # out of memory with the card to itself
            if not ok and not real: t.setdefault('pending', {})[gname] = 'ran out of memory while the card was shared; repeated on the quiet card at the end'; continue
            row = dict(runs=[s for s, _ in runs if not _.get('oom')], n_oom=real)
            if ok:
                nr = len(ok[0]['roll'][0]); row['params'] = ok[0].get('params', 0); row['roll_steps'] = nr
                row['one'] = stats([r['one'] for r in ok]); row['one_lp'] = stats([r['one_lp'] for r in ok])
                for k in sorted({4, 8, 16, nr} & set(range(1, nr+1))):
                    row[f'roll{k}'] = stats([[q[k-1] for q in r['roll']] for r in ok]); row[f'roll{k}_lp'] = stats([[q[k-1] for q in r['roll_lp']] for r in ok])
                row['roll_curve'] = np.mean([r['roll'] for r in ok], (0, 1)).tolist(); row['roll_curve_sd'] = np.std([np.mean(r['roll'], 0) for r in ok], 0).tolist() if len(ok) > 1 else [0.0]*nr
                row['ms_per_step'] = float(np.mean([r['sec_per_step'] for r in ok])*1e3); row['peak_mem_GB'] = float(np.max([r['peak_mem_GB'] for r in ok]))
            t['rows'][gname] = row
json.dump(tab, open(f'{R}/{a.name}.json', 'w'), indent=1)
for test, t in tab.items():
    print(f"\n== {test}  N={t['N']} nu={t['nu']:.3g} flows={t['ntraj']}")
    print(f"{'model':28s} {'seeds':>5s} {'one-step %':>16s} {'roll-end %':>16s} {'one lp %':>10s} {'roll-end lp %':>13s} {'ms':>8s} {'GB':>6s}")
    for g, r in sorted(t['rows'].items()):
        if 'one' not in r: print(f"{g:28s} out of memory"); continue
        e = f"roll{r['roll_steps']}"
        print(f"{g:28s} {r['one']['n_seed']:5d} {100*r['one']['mean']:8.3f} ± {100*r['one']['sd']:5.3f} {100*r[e]['mean']:8.2f} ± {100*r[e]['sd']:5.2f} {100*r['one_lp']['mean']:10.3f} {100*r[e+'_lp']['mean']:13.2f} {r['ms_per_step']:8.1f} {r['peak_mem_GB']:6.2f}" + (f"  ({r['n_oom']} OOM)" if r['n_oom'] else ''))
