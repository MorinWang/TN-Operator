"""Learning-rate pilot of a grid baseline, decided by a rule fixed in advance: of NAME_s0 (peak rate 1e-3) and
NAME_lr3e-4_s0 the one with the lower final one-step error on the validation set N256_val wins; seeds 1-4 are then
appended to a lane file at that rate. Derived models (--also NAME2 "ARGS2" LANE2 SEEDS) inherit the rate.
The choice is recorded in results/b2d/lr_pilot.json.
usage: python b2d_pick_lr.py fnoS "--model fno --width 32 --modes 24" B [--also fnoSmix "--mixres 128 256 512" C 5]"""
import argparse, json, os
p = argparse.ArgumentParser(); p.add_argument('name'); p.add_argument('args'); p.add_argument('lane'); p.add_argument('--also', nargs=4, action='append', default=[])
a = p.parse_args(); R = '/root/tnop/results/b2d'; Q = '/root/tnop/queue'; PY = '/root/tnop/venv/bin/python'; V = '--val /root/tnop/data/decay/N256_val'
val = {}
for lr, nm in (('1e-3', f'{a.name}_s0'), ('3e-4', f'{a.name}_lr3e-4_s0')):
    if os.path.exists(f'{R}/{nm}.json'): val[lr] = json.load(open(f'{R}/{nm}.json'))['final'][0]['one']
best = min(val, key=val.get); sfx = '' if best == '1e-3' else '_lr3e-4'; flag = '' if best == '1e-3' else ' --lr 3e-4'
F = f'{R}/lr_pilot.json'; rec = json.load(open(F)) if os.path.exists(F) else {}; rec[a.name] = dict(val_one_step=val, chosen=best, rule='lower final one-step error on N256_val, seed 0'); json.dump(rec, open(F, 'w'), indent=1)
def add(lane, name, args, seeds):
    with open(f'{Q}/b2d_{lane}.txt', 'a') as f:
        for s in seeds: f.write(f'{PY} b2d_train.py --name {name}{sfx}_s{s} {args}{flag} --seed {s} {V} > ../logs/b2d/{name}{sfx}_s{s}.out 2>&1\n')
add(a.lane, a.name, a.args, range(1, 5))
for name2, args2, lane2, n2 in a.also: add(lane2, name2, args2, range(int(n2)))
print(a.name, val, 'chosen', best, flush=True)
