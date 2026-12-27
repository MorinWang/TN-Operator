"""Writes results/b2d/summary.md from the result files of the b2d stream (numbers only from the JSON files next to it).
Every table names the file it was read from. Sections whose files do not exist yet say so.
usage: python b2d_summary.py [RESULT_DIR]     (default /root/tnop/results/b2d; works on the local copy too)"""
import json, os, re, sys, glob, time, numpy as np
R = sys.argv[1] if len(sys.argv) > 1 else '/root/tnop/results/b2d'; L = []
def J(n):
    f = f'{R}/{n}.json'; return json.load(open(f)) if os.path.exists(f) else None
def pm(s, k=100, d=2): return f"{k*s['mean']:.{d}f} ± {k*s['sd']:.{d}f}"
def table(head, rows): L.append('| ' + ' | '.join(head) + ' |'); L.append('|' + '---|'*len(head)); L.extend('| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows); L.append('')
NAMES = dict(lag_Nc64_K4='Flow-map operator (reads 64², 4 stages)', fnoS='FNO small (width 32, 24 modes)', fnoL='FNO large (width 64, 32 modes)', unet='U-Net (9.0 M parameters, circular padding)',
             fnoSmix='FNO small, trained on 128/256/512 resampled', fnoSaug='FNO small, random shifts in training', fnoup64='Coarse FNO on 64² + Fourier upsampling', fnoup128='Coarse FNO on 128² + Fourier upsampling',
             **{'fnoup64@keep': 'same, fine modes copied from the input', 'fnoup128@keep': 'same (128²), fine modes copied from the input', 'fnoS_lr3e-4': 'FNO small, rate 3e-4 (pilot)', 'fnoL_lr3e-4': 'FNO large, rate 3e-4 (pilot)', 'unet_lr3e-4': 'U-Net, rate 3e-4 (pilot)'},
             coarse32='Solver 32² (2/3 rule)', coarse64='Solver 64² (2/3 rule)', coarse128='Solver 128² (2/3 rule)', coarse256='Solver 256² (floor of the pull-back scheme)', coarse32p='Solver 32², padding rule', coarse64p='Solver 64², padding rule',
             coarse128p='Solver 128², padding rule', coarse32e='Solver 32², padded + fitted eddy damping', coarse64e='Solver 64², padded + fitted eddy damping', coarse128e='Solver 128², padded + fitted eddy damping', coarse32pf='Solver 32², padded, forcing along the path', coarse64pf='Solver 64², padded, forcing along the path', coarse128pf='Solver 128², padded, forcing along the path',
             coarse256pf='Solver 256², forcing along the path (floor of the scheme)', coarse32ef='Solver 32², path forcing + fitted eddy damping', coarse64ef='Solver 64², path forcing + fitted eddy damping', coarse128ef='Solver 128², path forcing + fitted eddy damping',
             lag0='Frozen flow', persist='No change')
ORDER = list(NAMES)
L += ['# b2d: two-dimensional learning and baselines, result summary', '', f'Written by `code/b2d_summary.py` on {time.strftime("%Y-%m-%d %H:%M")} from the JSON files in this folder. Errors are relative L2 errors of the vorticity in per cent,',
      'mean ± s.d. over seeds and test flows (8 flows per resolution, 4 at 4096²). One step is 0.5 time units (half a turnover time) for decaying turbulence and 0.2 for the forced flow.', '']
done = sorted(os.path.basename(f)[:-5] for f in glob.glob(f'{R}/*.json') if os.path.exists(f[:-5] + '.pt') or re.search(r'_s\d+\.json$', f)); grp = {}
for d in done: grp.setdefault(re.sub(r'_s\d+$', '', d), []).append(d)
L += ['## 0. What is finished', '', f'{len(done)} training runs have a log file here. Seeds finished per configuration: ' + ', '.join(f'{g} ({len(v)})' for g, v in sorted(grp.items())) + '.', '']

# ---- headlines (each with its file)
H = ['## Headline numbers', '']; Tq, Kq, Dq, Cq = J('table_decay'), J('table_kolmo'), J('table_dye'), J('closure')
def g(t, test, k, m='one'):
    r = (t or {}).get(test, {}).get('rows', {}).get(k, {}); return r.get(m) if 'one' in r else None
def f(x, d=2): return f"{100*x['mean']:.{d}f} ± {100*x['sd']:.{d}f}%" + (f" ({x['n_seed']} seeds)" if x['n_seed'] > 1 else ' (1 seed)' if x.get('n_seed') == 1 and False else '')
if Tq:
    a = 'N256_test'; items = [(n, g(Tq, a, k), g(Tq, a, k, 'roll16')) for k, n in (('lag_Nc64_K4', 'flow-map operator'), ('coarse64', 'solver 64²'), ('coarse64e', 'solver 64² with fitted eddy damping'), ('unet', 'U-Net'), ('fnoS', 'FNO small'), ('fnoL', 'FNO large'), ('lag0', 'frozen flow'), ('persist', 'no change'))]
    H.append('- 256² (training resolution), one step and 16 steps: ' + '; '.join(f'{n} {f(o)} and {f(r)}' for n, o, r in items if o) + '. `table_decay.json`')
    for test in ('N1024_test', 'N4096_test'):
        items = [(n, g(Tq, test, k), g(Tq, test, k, 'roll16')) for k, n in (('lag_Nc64_K4', 'operator'), ('coarse64', 'solver 64²'), ('coarse64p', 'solver 64², padding rule'), ('coarse64e', 'solver 64², eddy damping'), ('coarse128', 'solver 128²'), ('unet', 'U-Net'), ('fnoS', 'FNO small'))]
        if any(o for _, o, _ in items): H.append(f"- {test[1:-5]}², never seen in training ({Tq[test]['ntraj']} flows): " + '; '.join(f'{n} {f(o)} and {f(r)}' for n, o, r in items if o) + '. `table_decay.json`')
if Cq and Cq.get('decay'):
    for Nc in (32, 64):
        best = []
        for test in ('N512_test', 'N1024_test'):
            pr = {k: v for k, v in Cq['decay'].get(test, {}).get('pairs', {}).items() if k.endswith(f'|coarse{Nc}e') and re.search(rf'_Nc{Nc}(_|\|)', k) and 'one' in v}
            if pr: k = min(pr, key=lambda q: pr[q]['one']['ratio']); c = pr[k]; e = c.get('roll16') or c['roll_end']; best.append(f"{test[1:-5]}²: best learned row {k.split('|')[0]} ({c['one']['seeds']} seed{'s' if c['one']['seeds'] > 1 else ''}), ratio {c['one']['ratio']:.2f} for one step and {e['ratio']:.2f} for 16 steps")
        if best: H.append(f'- Closure test on the {Nc}² grid, learned error / error of the solver with fitted eddy damping (below 0.7 passes): ' + '; '.join(best) + '. `closure.json`')
if Kq and g(Kq, 'N256_test', 'coarse64'):
    a = 'N256_test'; items = [(n, g(Kq, a, k), g(Kq, a, k, 'roll8')) for k, n in (('kol_Nc64_n80', 'operator 64², 80 trajectories'), ('kol_Nc64_n160', 'operator 64², 160 trajectories'), ('kol_Nc32_n80', 'operator 32², 80 trajectories'), ('kolhybe_Nc32_n80', 'damped 32² solver + learned correction'), ('kolhybef_Nc32_n80', 'the same with path forcing'),
              ('coarse64', 'solver 64², two-point forcing'), ('coarse64pf', 'solver 64², forcing along the path'), ('coarse64ef', 'the same with eddy damping'), ('coarse32ef', 'solver 32², path forcing and eddy damping'), ('coarse256pf', 'floor of the scheme'))]
    H.append('- Forced flow at 256², one step and 8 steps: ' + '; '.join(f'{n} {f(o)} and {f(r)}' for n, o, r in items if o) + '. `table_kolmo.json`')
if Dq:
    i = lambda r: r['rec_steps'].index(16); H.append('- Dye front at 4096² after 16 steps, displacement in cells (8 flows × 3 shapes): ' + '; '.join(f"{NAMES.get(k, k).split(' (')[0]} {r['shift_mean'][i(r)]:.2f} ± {r['shift_sd'][i(r)]:.2f}" for k, r in Dq.items() if not k.startswith('_')) + '. `table_dye.json`')
q = J('timing_quiet') or J('timing_shared')
if q:
    gg = {(r['test'], r['model']): r for r in q['rows'] if not r.get('oom')}; o1, s1, c1 = (gg.get(('N256_test', m)) for m in ('operator lag_Nc64_K4_s0', 'solver 64, default K=8 sub0=2', 'solver 64, K=2 sub0=1'))
    if o1 and s1 and c1: H.append(f"- Time per step at 256², batch 1: operator {o1['ms_batch1']:.1f} ms, solver 64² {s1['ms_batch1']:.1f} ms with its default 32 RK4 steps and {c1['ms_batch1']:.1f} ms with {c1['rk4_steps']} (one-step error {100*c1['one_step_err']:.2f}% against {100*s1['one_step_err']:.2f}%); see section 2. `{'timing_quiet' if J('timing_quiet') else 'timing_shared'}.json`")
L += H + ['']

# ---- 1 consolidated table
T = J('table_decay'); L += ['## 1. Consolidated table, decaying turbulence (`table_decay.json`, per-flow values in `eval_decay.json`)', '']
if T:
    L += ['All learned models were trained at 256² only (viscosity 5e-4), 60 epochs, batch 16, same optimiser. Finer grids have lower viscosity (ν ∝ N⁻²) and were never seen in training.',
          '"low-pass" is the error of the fields truncated to |k| < 32. Time and memory: one rollout step, batch 1, after one warm-up step, measured while other jobs shared the card (see section 2 for a fair timing).', '']
    for test, t in T.items():
        L.append(f"**{test}** (N = {t['N']}, ν = {t['nu']:.3g}, {t['ntraj']} flows)"); L.append(''); rows = []
        for k in ORDER + sorted(set(t['rows']) - set(ORDER)):
            r = t['rows'].get(k)
            if r is None: continue
            if 'one' not in r: rows.append([NAMES.get(k, k), '-', 'out of memory on the 24 GB card', '', '', '', '', '']); continue
            e = f"roll{r['roll_steps']}"; rows.append([NAMES.get(k, k), r['one']['n_seed'], pm(r['one'], d=3 if r['one']['mean'] < 0.03 else 2), pm(r[e]), f"{100*r['one_lp']['mean']:.2f}", f"{100*r[e + '_lp']['mean']:.1f}", f"{r['ms_per_step']:.1f}", f"{r['peak_mem_GB']:.2f}"])
        table(['model', 'seeds', 'one step', '16 steps', 'one step, low-pass', '16 steps, low-pass', 'ms per step', 'peak GB'], rows)
        if t.get('pending'): L += ['Not yet evaluated on a quiet card (ran out of memory only because the card was shared): ' + ', '.join(t['pending']) + '.', '']
else: L += ['Not written yet.', '']
P = J('lr_pilot')
if P: L += ['Learning-rate pilot of the grid baselines (`lr_pilot.json`; rule fixed in advance: lower one-step validation error of seed 0): ' + '; '.join(f"{k}: {', '.join(f'{lr} gives {100*v:.2f}%' for lr, v in q['val_one_step'].items())}, chosen {q['chosen']}" for k, q in P.items()) + '.', '']

# ---- 2 timing
L += ['## 2. How the time per step is measured, and a fair ratio', '',
      '**In the consolidated table** (`ms_per_step` of `table_decay.json`): one flow, batch 1, one warm-up step, then 16 rollout steps between two `torch.cuda.synchronize()` calls, no metrics inside the timed block. The card was shared with several training jobs, so the absolute values are inflated and noisy.', '',
      '**What the solver does in one step.** `CoarseSolverMap(K=8, sub=2)` integrates the coarse vorticity with K stages; each stage takes 2·sub RK4 steps, with sub = max(2, ⌈Δt/(2K) · (max|u| + max|v|) / (0.4 Δx_coarse)⌉). At 64² and Δt = 0.5 this gives sub = 2, so **32 RK4 steps = 128 right-hand sides = 640 FFTs** of a 64² array per step, each a separate small GPU call.',
      'The solver part of a step is therefore set by the number of GPU calls, not by the coarse grid (32², 64² and 128² take nearly the same time) and hardly by the batch; the rest of a step is the pull-back of the fine field, which the operator shares. The operator makes one pass through a four-layer FNO on 64² and 8 velocity look-ups.', '']
for tag, ttl in (('timing_quiet', 'Card quiet (final pass)'), ('timing_shared', 'Card shared with the training jobs')):
    q = J(tag)
    if not q: L += [f'`{tag}.json`: not written yet.', '']; continue
    L += [f"**{ttl}** (`{tag}.json`; {q['method']}):", '']; rows = []
    for r in q['rows']:
        if r.get('oom'): rows.append([r['test'], r['model'], 'out of memory', '', '', '', '']); continue
        rows.append([r['test'], r['model'], r.get('rk4_steps', ''), f"{100*r['one_step_err']:.3f}", f"{r['ms_batch1']:.1f}", f"{r['ms_batch8']:.1f}", f"{r['ms_per_field_batch8']:.1f}"])
    table(['test', 'model', 'RK4 steps', 'one-step error %', 'ms, batch 1', 'ms, batch 8', 'ms per field, batch 8'], rows)
    g = {(r['test'], r['model']): r for r in q['rows'] if not r.get('oom')}
    for test in ('N256_test', 'N1024_test'):
        o, s8, s2 = g.get((test, 'operator lag_Nc64_K4_s0')), g.get((test, 'solver 64, default K=8 sub0=2')), g.get((test, 'solver 64, K=2 sub0=1'))
        if o and s8 and s2: L.append(f"- {test}: solver 64² / operator = {s8['ms_batch1']/o['ms_batch1']:.1f}× (batch 1, default 32 RK4 steps), {s2['ms_batch1']/o['ms_batch1']:.1f}× (batch 1, solver with {s2['rk4_steps']} RK4 steps, error {100*s2['one_step_err']:.2f}% against {100*s8['one_step_err']:.2f}%), "
                                    f"{s8['ms_batch8']/o['ms_batch8']:.1f}× (batch 8, default), {s2['ms_batch8']/o['ms_batch8']:.1f}× (batch 8, {s2['rk4_steps']} RK4 steps).")
    L.append('')
q = J('timing_quiet') or J('timing_shared')
if q:
    g = {(r['test'], r['model']): r for r in q['rows'] if not r.get('oom')}; o1, s1, c1 = (g.get(('N256_test', m)) for m in ('operator lag_Nc64_K4_s0', 'solver 64, default K=8 sub0=2', 'solver 64, K=2 sub0=1'))
    o2, s2, c2 = (g.get(('N1024_test', m)) for m in ('operator lag_Nc64_K4_s0', 'solver 64, default K=8 sub0=2', 'solver 64, K=2 sub0=1'))
    if all((o1, s1, c1, o2, s2, c2)):
        L += [f"**Reading** (from `{'timing_quiet' if J('timing_quiet') else 'timing_shared'}.json`). The default solver takes {s1['rk4_steps']} RK4 steps; with {c1['rk4_steps']} its one-step error is {100*c1['one_step_err']:.3f}% instead of {100*s1['one_step_err']:.3f}% at 256² "
              f"and {100*c2['one_step_err']:.3f}% instead of {100*s2['one_step_err']:.3f}% at 1024², so the fair comparison is with the cheaper setting: the operator is then {c1['ms_batch1']/o1['ms_batch1']:.1f}× faster at 256² and {c2['ms_batch1']/o2['ms_batch1']:.1f}× at 1024² with batch 1, "
              f"and {c1['ms_batch8']/o1['ms_batch8']:.1f}× and {c2['ms_batch8']/o2['ms_batch8']:.1f}× with batch 8. The solver time barely depends on the batch or on the coarse grid because it is hundreds of very small GPU calls; "
              "on fine grids and larger batches the pull-back of the fine field, which both methods share, takes most of the time. The ratios of the consolidated table (default solver, batch 1, shared card) overstate the advantage.", '']

# ---- 3 closure
C = J('closure'); L += ['## 3. The closure test (`closure.json`, tables `table_closure.json`, per-flow values `eval_closure.json`)', '',
      'Question: does a learned map that reads an Nc × Nc grid beat the pseudo-spectral solver on the same grid when that grid under-resolves the flow? Three solvers per grid: 2/3 rule; padding rule (all modes active); padding rule with a spectral eddy damping c·ω_rms·(k/k_max)^2p whose two numbers are fitted on training trajectories (`eddy_tune.json`).',
      'Ratio = mean over flows of (seed-averaged learned error / solver error). The margin set in `02_workload.md` is a ratio of 0.7 or lower. Naming: lag = trained at 256²; hi512, hi1024 = trained at that resolution; mixRe = trained on 256² + 512² + 1024²; hyb… = solver in the loop + learned correction (hybe: on the damped solver); _aug = random shifts in training; _u4 = four-step unrolled training.', '']
Ed = J('eddy_tune')
if Ed: L += ['Fitted eddy damping (`eddy_tune.json`): ' + '; '.join(f"{k}: p = {q['p']}, c = {q['c']:g}, one-step error on the fitting sets {', '.join(f'{100*a:.2f}%' for a in q['err'])} against {', '.join(f'{100*a:.2f}%' for a in q['err_no_closure'])} without" for k, q in Ed.items()) + '.', '']
def closure_tables(part, tests, ncs):
    for test in tests:
        t = (C or {}).get(part, {}).get(test)
        if not t: continue
        for Nc in ncs:
            rows = []
            for pr, c in sorted(t['pairs'].items()):
                name, sol = pr.split('|')
                if not re.search(rf'_Nc{Nc}(_|$)', name) or 'one' not in c: continue
                e = c.get('roll16') or c['roll_end']; a = c['one']
                rows.append([name, a['seeds'], sol, f"{100*a['learned']:.2f}", f"{100*a['solver']:.2f}", f"{a['ratio']:.2f} ± {a['ratio_sd']:.2f}", f"{a['wins']}/{a['flows']}", f"{100*e['learned']:.1f}", f"{100*e['solver']:.1f}", f"{e['ratio']:.2f} ± {e['ratio_sd']:.2f}", f"{e['wins']}/{e['flows']}"])
            if rows: L.append(f"**{test}, {Nc}² grid** (ν = {t['nu']:.3g})"); L.append(''); table(['learned', 'seeds', 'solver', 'one step: learned %', 'solver %', 'ratio', 'flows won', '16 steps: learned %', 'solver %', 'ratio', 'flows won'], rows)
if C and C.get('decay'): closure_tables('decay', ['N256_test', 'N512_test', 'N1024_test', 'N2048_test', 'N4096_test'], (32, 64, 16))
else: L += ['Not written yet.', '']
U = (C or {}).get('unresolved')
if U: L += ['Share of the enstrophy beyond the coarse grid (`unresolved.json`): ' + '; '.join(f"{k}: " + ', '.join(f"{Nc}²: {100*q[f'enstrophy_beyond_{Nc}']:.0f}%" for Nc in (16, 32, 64, 128)) for k, q in sorted(U.items())) + '.', '']

# ---- 4 forced flow
K = J('table_kolmo'); L += ['## 4. Forced Kolmogorov flow against training-set size (`table_kolmo.json`, `eval_kolmo.json`)', '']
if K:
    L += ['ν = 1e-3, forcing wavenumber 4, drag 0.1, one step 0.2 time units, 20,000 gradient steps for every training-set size. Names: kol_Nc{grid}_n{trajectories}; kolhybe = damped solver + learned correction; kolf, kolhybef = the same two with the forcing integrated along the path.',
          '**The forcing quadrature matters more than anything learned.** `FlowMapNO.forward` and `CoarseSolverMap` add the forcing with a trapezoid rule over the two end points of a step. Integrating it along the K stages of the map (rows "forcing along the path", `PathForcing` in `b2d_models.py`) removes most of the error of the solver maps, so the rows with the two-point rule are not a fair solver baseline for the forced flow.', '']
    r = K.get('N256_test', {}).get('rows', {}); pick = lambda k: r.get(k, {}).get('one')
    if pick('coarse64pf') and pick('coarse64'):
        e = lambda k, m='one': f"{100*r[k][m]['mean']:.2f}%"; ops = [k for k in ('kol_Nc64_n160', 'kol_Nc64_n80') if pick(k)]
        L += [f"On the 256² test flows: solver 64² with the two-point rule {e('coarse64')} per step and {e('coarse64', 'roll8')} after 8 steps; with the forcing along the path {e('coarse64pf')} and {e('coarse64pf', 'roll8')}"
              + (f"; flow-map operator ({ops[0]}) {e(ops[0])} and {e(ops[0], 'roll8')}" if ops else '') + '.', '']
    for test, t in K.items():
        rows = []
        for k, r in sorted(t['rows'].items(), key=lambda q: (not q[0].startswith('kol'), q[0])):
            if 'one' not in r: continue
            rows.append([NAMES.get(k, k), r['one']['n_seed'], pm(r['one']), pm(r['roll4']) if 'roll4' in r else '', pm(r['roll8']) if 'roll8' in r else '', pm(r['roll16'], d=1) if 'roll16' in r else '', f"{r['ms_per_step']:.1f}"])
        L.append(f"**{test}** ({t['ntraj']} flows)"); L.append(''); table(['model', 'seeds', 'one step', '4 steps', '8 steps', '16 steps', 'ms per step'], rows)
    if C and C.get('kolmo'): closure_tables('kolmo', list(C['kolmo']), (32, 64))
else: L += ['Not written yet.', '']

# ---- 5 ablations
A = J('table_ablate'); L += ['## 5. Ablations of the operator (`table_ablate.json`, `table_ablate_st*.json`, `jac.json`)', '']
if A:
    for test, t in A.items():
        rows = [[k, r['one']['n_seed'], pm(r['one'], d=3), pm(r[f"roll{r['roll_steps']}"]), f"{100*r['one']['sd_seed']:.3f}"] for k, r in sorted(t['rows'].items()) if 'one' in r]
        L.append(f'**{test}**'); L.append(''); table(['configuration', 'seeds', 'one step', '16 steps', 's.d. over seeds, one step'], rows)
else: L += ['`table_ablate.json`: not written yet.', '']
rows = []
for s in (1, 2, 4, 8):
    q = J(f'table_ablate_st{s}')
    for test, t in (q or {}).items():
        for k, r in sorted(t['rows'].items()):
            if 'one' in r: rows.append([f'{0.25*s:g}', test, k, r['one']['n_seed'], pm(r['one']), pm(r[f"roll{r['roll_steps']}"], d=1), r['roll_steps']])
if rows: L += ['Step length (turnover times; every start frame used, 5,760 gradient steps each; the rollout covers 8 time units):', '']; table(['step', 'test', 'model', 'seeds', 'one step', 'end of rollout', 'rollout steps'], rows)
Jc = J('jac')
if Jc:
    g = {}
    for m, r in Jc.items(): g.setdefault(re.sub(r'_s\d+$', '', m), []).append(r)
    L += ['Area preservation: Jacobian determinant of the one-step backward map on a 1024² grid (`jac.json`; exact incompressible flow: 1 everywhere).', '']
    table(['map', 'seeds', 'mean |det − 1| %', 's.d. of det %', 'largest |det − 1| %'], [[k, len(v), f"{100*np.mean([r['mean_abs_dev'] for r in v]):.3f}", f"{100*np.mean([r['std'] for r in v]):.3f}", f"{100*np.max([r['max_abs_dev_worst'] for r in v]):.1f}"] for k, v in sorted(g.items())])

# ---- 6 dye
D = J('table_dye'); L += ['## 6. Dye transport at 4096² (`table_dye.json`, per flow in `dye_N4096*.json`)', '']
if D:
    L += ['Front displacement in cells of the 4096² grid against the dye moved by the DNS maps; 8 flows × 3 dye shapes (disc, stripes, six discs); mean ± s.d. over flows and shapes; seeds averaged first. One step is 0.5 time units.', '']; rows = []
    for k, r in D.items():
        if k.startswith('_'): continue
        i = [r['rec_steps'].index(s) for s in (4, 8, 12, 16)]; rows.append([NAMES.get(k, k), r['n_seed'], r['n_flow']] + [f"{r['shift_mean'][j]:.2f} ± {(r['shift_sd'] or [0]*99)[j]:.2f}" for j in i] + [f"{r['shift_sd_seed'][i[-1]]:.2f}" if r.get('shift_sd_seed') else ''])
    table(['maps', 'seeds', 'flows', '4 steps', '8 steps', '12 steps', '16 steps', 's.d. over seeds, 16 steps'], rows)
else: L += ['Not written yet.', '']
open(f'{R}/summary.md', 'w').write('\n'.join(L) + '\n'); print(f'{R}/summary.md written, {len(L)} lines')
