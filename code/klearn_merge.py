"""Join the per-M rollout results evalB_finalM{5,10,20}.json into evalB_final.json."""
import json, os
R = '/root/tnop/results/klearn'; out = {}
for M in (5, 10, 20):
    f = f'{R}/evalB_finalM{M}.json'
    if not os.path.exists(f): continue
    r = json.load(open(f)); out[f'M{M}'] = r[f'M{M}']; out.setdefault('args', r['args']); out.setdefault('trajs', r['trajs'])
json.dump(out, open(f'{R}/evalB_final.json', 'w')); print('merged', [k for k in out if k.startswith('M')])
