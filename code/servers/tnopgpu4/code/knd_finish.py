"""Post-processing of the knd runs; safe to run again and again (only missing pieces are computed).
 1. finished tensor-train runs whose grid reference appeared later: compare the saved trains with the grid snapshots (knd_post)
 2. bond dimensions needed by the grid snapshots, both layouts (knd_rank)
 3. fits and tables (knd_analyze) -> summary.json"""
import json, glob, os, re, subprocess, sys
R = '/root/tnop/results/knd'; P = sys.executable
def load(tag):
    try: return json.load(open(f'{R}/{tag}.json'))
    except Exception: return None
for fn in sorted(glob.glob(f'{R}/*.json')):
    tag = os.path.basename(fn)[:-5]; m = re.match(r'(?:scan_)?([a-z]+_[a-z0-9]+)_d(\d)_(pairs|fused|tt)_N(\d+)_', tag)
    if not m: continue
    l = load(tag)
    if not l or not l.get('finished') or l['args'].get('snap') == 0: continue
    test, d, N = m.group(1), int(m.group(2)), int(m.group(4))
    cands = [f'{test}_d{d}_dense_N{n}' for n in ([N] if d < 3 else []) + [{1: 4096, 2: 128, 3: 32}[d]]]
    ref = next((c for c in cands if glob.glob(f'{R}/snap/{c}_s*.npy')), None)
    if ref is None: continue
    todo = [r['step'] for r in l['steps'] if os.path.exists(f'{R}/snap/{tag}_s{r["step"]}_tt.npz') and os.path.exists(f'{R}/snap/{ref}_s{r["step"]}.npy') and ('err_vs_dense' not in r or l.get('ref', l['args'].get('ref')) != ref)]
    rl = load(ref)
    if todo and rl and (rl.get('finished') or max(todo) < len(rl['steps']) - 1):
        print('post', tag, ref, todo, flush=True); subprocess.run([P, 'knd_post.py', tag, ref], stdout=subprocess.DEVNULL)
for fn in sorted(glob.glob(f'{R}/*_dense_N*.json')):
    tag = os.path.basename(fn)[:-5]; l = load(tag)
    if not l or not l.get('finished') or '_dt' in tag: continue
    d, N = l['d'], l['N']
    if (d, N) not in ((1, 1024), (2, 64), (2, 128), (3, 32)) or tag.startswith('ts_mix'): continue
    snaps = glob.glob(f'{R}/snap/{tag}_s*.npy'); rk = load('rank_' + tag)
    if snaps and (rk is None or len(rk['steps']) < len(snaps)):
        print('rank', tag, flush=True); subprocess.run([P, 'knd_rank.py', tag, 'fused' if d == 1 else 'fused,pairs'], stdout=subprocess.DEVNULL)
subprocess.run([P, 'knd_analyze.py'], stdout=subprocess.DEVNULL); print('summary written', flush=True)
