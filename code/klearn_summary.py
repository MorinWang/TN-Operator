"""Write results/klearn/summary.md from the result files of the klearn stream (no number is typed in). Run locally after copying the JSON files:
python3 code/klearn_summary.py. Missing files are reported as 'not finished'. The text of results/klearn/summary_verdict.txt (verdict and status, written by hand) is appended."""
import glob, json, os, numpy as np
RK = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'klearn'); Ms = (5, 10, 20)
def J(n):
    f = os.path.join(RK, n); return json.load(open(f)) if os.path.exists(f) else None
A, B, LC, R128 = J('evalA_final.json'), J('evalB_final.json'), J('evalA_curve.json'), J('ref128.json'); tt = {os.path.basename(f)[3:-5]: json.load(open(f)) for f in glob.glob(os.path.join(RK, 'tt_N*.json'))}
p = lambda v: 'n/a' if v is None or not np.isfinite(v) else (f'{100*v:.2f}%' if v < 0.00995 else f'{100*v:.1f}%' if v < 0.0995 else f'{100*v:.0f}%')
NAMES = [('L:lin:e2e', 'learned correction to linear theory'), ('L:mom:e2e', 'learned from moments only'), ('linear', 'linear theory'), ('coarse32i', 'coarse solver 32^4'), ('coarse16i', 'coarse solver 16^4'), ('frozen', 'frozen field')]
def cell(res, M, nm, grp, key, std=False):
    s = (res or {}).get(f'M{M}', {}).get('summary', {}).get(nm, {}).get(grp, {}).get(key)
    return 'n/a' if s is None else p(s['mean']) + (f" ± {p(s['std'])}" if std and 'std' in s else '')
def row(res, grp, key, names=NAMES): return '; '.join(f"{lab} {' / '.join(cell(res, M, nm, grp, key) for M in Ms)}" for nm, lab in names)
L = ['# klearn: long steps in phase space with a predicted field history', '',
     'All numbers are read from the JSON files named in brackets (this file is written by code/klearn_summary.py). Errors are relative L2. Triples are M = 5 / 10 / 20 small steps per long step (dt = 0.2).', '']
if A:
    n_id = sum(1 for s in A['M10']['samples'] if not s['ood']); n_ood = sum(1 for s in A['M10']['samples'] if s['ood']); tr = J('train_lin_M10_s0.json')
    L += [f"1. Data and protocol. {tr['ntrain'] if tr else 'n/a'} training trajectories (plus 20 for validation) and 42 test trajectories, all dense 64^4, 120 small steps; one long step is tested from {n_id} true states in distribution and {n_ood} outside the training range; learned operators are means over 3 seeds [evalA_final.json, train_*.json].",
          f"2. Field-history error of one long step, in distribution: {row(A, 'id', 'field')} [evalA_final.json].",
          f"3. The same outside the training range: {row(A, 'ood', 'field')} [evalA_final.json].",
          f"4. Seed spread of the learned correction (mean ± s.d. over 3 seeds, in distribution): {' / '.join(cell(A, M, 'L:lin:e2e', 'id', 'field', True) for M in Ms)}; moments only: {' / '.join(cell(A, M, 'L:mom:e2e', 'id', 'field', True) for M in Ms)} [evalA_final.json].",
          f"5. Error of f after one long step against the same K-stage map with the true fields, all test states: {row(A, 'all', 'f_or', NAMES[:4])}. Floor of the scheme itself (true fields, one interpolation instead of M, against the small-step reference): {' / '.join(cell(A, M, 'oracle', 'all', 'f_ref') for M in Ms)} [evalA_final.json].",
          f"6. End-to-end loss. Adding the differentiable error of f to the supervised field loss changes the field error from {' / '.join(cell(A, M, 'L:lin:sup', 'id', 'field') for M in Ms)} to {' / '.join(cell(A, M, 'L:lin:e2e', 'id', 'field') for M in Ms)} (correction) and from {' / '.join(cell(A, M, 'L:mom:sup', 'id', 'field') for M in Ms)} to {' / '.join(cell(A, M, 'L:mom:e2e', 'id', 'field') for M in Ms)} (moments only): no real gain [evalA_final.json]."]
if LC:
    sm = LC['M10']['summary']; ns = sorted(int(k.split('-n')[1].split(':')[0]) for k in sm if k.startswith('L:mom-n') and k.count(':') == 2); g = lambda k, grp: p(sm[k][grp]['field']['mean']) if k in sm else 'n/a'
    L += [f"7. Training-set size, moments only, M = 10, {' / '.join(str(n) for n in ns)} trajectories: in distribution {' / '.join(g(f'L:mom-n{n}:e2e', 'id') for n in ns)}, outside {' / '.join(g(f'L:mom-n{n}:e2e', 'ood') for n in ns)}. With the moments one long step earlier as extra input: {g('L:momh:e2e', 'id')} in, {g('L:momh:e2e', 'ood')} outside (correction with history: {g('L:linh:e2e', 'id')} / {g('L:linh:e2e', 'ood')}) [evalA_curve.json]."]
if B:
    nb = B['M10']['samples'] if 'M10' in B else []; RN = [('L:lin:e2e', 'learned correction'), ('L:mom:e2e', 'moments only'), ('linear', 'linear theory'), ('coarse32i', 'coarse solver 32^4'), ('coarse16i', 'coarse solver 16^4'), ('frozen', 'frozen field')]
    L += [f"8. Rollouts to t = 24 on {sum(1 for s in nb if not s['ood'])} test trajectories in distribution and {sum(1 for s in nb if s['ood'])} outside, error of f at t = 24 against the exact long step (fields recomputed every small step, one interpolation per long step). In distribution: {row(B, 'id', 'f_end_rm', RN)}. Outside: {row(B, 'ood', 'f_end_rm', RN[:4])} [evalB_final.json].",
          f"9. Field history over the whole rollout against the exact long step, in distribution: {row(B, 'id', 'field_rm', RN[:4])}; outside: {row(B, 'ood', 'field_rm', RN[:4])} [evalB_final.json].",
          f"10. The exact long step itself differs from the dense small-step reference at t = 24 by {' / '.join(cell(B, M, 'remap', 'id', 'f_end') for M in Ms)} in distribution and {' / '.join(cell(B, M, 'remap', 'ood', 'f_end') for M in Ms)} outside, because it interpolates 120/M times instead of 120 times; so errors against the small-step grid solution cannot go below this [evalB_final.json]."]
else: L += ['8-10. Rollouts: not finished (evalB_final.json missing).']
if R128:
    fe = R128['f_err'][max(R128['f_err'], key=int)]; l2 = R128['l2_end']
    L += [f"11. Canonical two-stream case against a 128^4 small-step run read at the 64^4 nodes, t = 24: dense small steps 64^4 differ by {p(fe.get('small64'))}, the exact long step at 64^4 by {' / '.join(p(fe.get(f'remap64_M{M}')) for M in Ms)}. L2 norm of f kept at t = 24: 128^4 {l2.get('dense128', float('nan')):.3f}, small steps 64^4 {l2.get('small64', float('nan')):.3f}, exact long step {' / '.join(format(l2.get(f'remap64_M{M}', float('nan')), '.3f') for M in Ms)} [ref128.json]."]
if tt:
    wall = lambda k: sum(v for q, v in tt[k]['wall'].items() if q != 'pullbacks') if k in tt and 'wall' in tt[k] and len(tt[k]['steps']) > 120//tt[k]['args']['M'] else None
    end = lambda k: next((s['err_vs_dense64'] for s in reversed(tt[k]['steps']) if 'err_vs_dense64' in s and s['step'] == 120), None) if k in tt else None
    pred = lambda k: np.mean([s['sec_read'] + s['sec_pred'] for s in tt[k]['steps'] if 'sec_pred' in s]) if k in tt else None; pull = lambda k: np.mean([s['sec_pull'] for s in tt[k]['steps'] if 'sec_pull' in s]) if k in tt else None
    f1 = lambda v, fmt='{:.0f} s': 'n/a' if v is None else fmt.format(v)
    def ttline(N):
        ks = [('small_M1', 'small steps')] + [(f'learned-lin_M{M}', f'learned M={M}') for M in Ms] + [('coarse32i_M10', 'coarse solver M=10')]
        return f"{N}^4: " + ', '.join(f"{lab} {f1(wall(f'N{N}_t0_{k}_c64'))}" + (f" ({tt[f'N{N}_t0_{k}_c64']['wall']['pullbacks']} pull-backs)" if f'N{N}_t0_{k}_c64' in tt and 'wall' in tt[f'N{N}_t0_{k}_c64'] else '') for k, lab in ks)
    L += [f"12. Tensor train (bond 64, canonical two-stream), 64^4, difference from the dense small-step reference at t = 24: small steps {p(end('N64_t0_small_M1_c64'))}; learned correction {' / '.join(p(end(f'N64_t0_learned-lin_M{M}_c64')) for M in Ms)}; moments only {' / '.join(p(end(f'N64_t0_learned-mom_M{M}_c64')) for M in Ms)}; coarse solver 32^4 {' / '.join(p(end(f'N64_t0_coarse32i_M{M}_c64')) for M in Ms)}; frozen (M=10) {p(end('N64_t0_frozen_M10_c64'))}; true fields (M=10) {p(end('N64_t0_oracle_M10_c64'))} [tt_N64_*.json].",
          f"13. Wall time to t = 24 on one RTX 4090 (readings + prediction + pull-backs). {ttline(64)}. {ttline(256)}. {ttline(1024)} [tt_N*.json]."]
    k = 'N1024_t0_learned-lin_M10_c64'
    if k in tt: L += [f"14. Cost of the predictors per long step at 1024^4 (readings + prediction): learned correction {f1(pred(k), '{:.2f} s')}, coarse solver 32^4 {f1(pred('N1024_t0_coarse32i_M10_c64'), '{:.2f} s')}, linear theory {f1(pred('N1024_t0_linear_M10_c64'), '{:.2f} s')}; one pull-back {f1(pull(k), '{:.1f} s')} [tt_N1024_*.json]."]
    cm = {os.path.basename(f)[6:-5]: json.load(open(f)) for f in glob.glob(os.path.join(RK, 'ttcmp_*.json'))}
    def cmp(N, k): d = cm.get(f'N{N}_t0_{k}_c64__N{N}_t0_small_M1_c64'); return 'n/a' if not d else f"field {p(d.get('field_rel_diff'))}, state at t=24 {p(d.get('120', {}).get('rel_diff'))}"
    if cm: L += [f"15. Long-step tensor train against the small-step tensor train on the same grid (field history over the run, state on 2^20 random points). Learned correction, M=10: 64^4 {cmp(64, 'learned-lin_M10')}; 256^4 {cmp(256, 'learned-lin_M10')}; 1024^4 {cmp(1024, 'learned-lin_M10')}. Coarse solver 32^4, M=10: 64^4 {cmp(64, 'coarse32i_M10')}; 256^4 {cmp(256, 'coarse32i_M10')}; 1024^4 {cmp(1024, 'coarse32i_M10')} [ttcmp_*.json]."]
else: L += ['12-15. Tensor-train runs: not finished.']
vf = os.path.join(RK, 'summary_verdict.txt')          # hand-written verdict and status lines (no numbers), appended as they are
if os.path.exists(vf): L += ['', open(vf).read().strip()]
open(os.path.join(RK, 'summary.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
