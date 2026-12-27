"""Fits and tables for the knd runs: reads every run JSON in the results directory and writes summary.json.
  linear Landau damping : decay rate and frequency from the peaks of the electric energy (peaks in a fixed time window)
  strong Landau damping : initial decay rate and later growth rate of the electric-energy peaks
  two-stream            : growth rate of the density mode amplitudes in the linear phase
  train against grid    : difference of the electric-energy curves, state error at the saved steps
numpy only; run on the server or locally on the copied JSON files (no experiment is run here)."""
import json, glob, os, sys, numpy as np
R = sys.argv[1] if len(sys.argv) > 1 else '/root/tnop/results/knd'
TH = json.load(open(f'{R}/theory.json'))
LIN_WIN = (1.0, 20.0); STR_WIN1 = (0.5, 5.5); STR_WIN2 = (20.0, 40.0); TSL_WIN = (28.0, 44.0); OB2_WIN = (36.0, 56.0)      # strong decay: the first two peaks


def peaks(t, y):
    """local maxima of y(t); position and height refined by a parabola through three points of log y -> (n,2) [time, log height]"""
    ly = np.log(np.maximum(y, 1e-300)); out = []
    for i in range(1, len(y)-1):
        if ly[i] > ly[i-1] and ly[i] >= ly[i+1]:
            a = 0.5*(ly[i-1] - 2*ly[i] + ly[i+1]); b = 0.5*(ly[i+1] - ly[i-1])
            out.append((t[i] - b/(2*a)*(t[1]-t[0]), ly[i] - b*b/(4*a)) if a < 0 else (t[i], ly[i]))
    return np.array(out).reshape(-1, 2)


def peak_fit(t, ee, win):
    """rate of the amplitude (half the slope of the log energy peaks) and frequency (pi / peak spacing)"""
    pk = peaks(t, ee); pk = pk[(pk[:, 0] >= win[0]) & (pk[:, 0] <= win[1])]
    if len(pk) < 2: return None
    sl, ic = np.polyfit(pk[:, 0], pk[:, 1], 1)
    return dict(gamma=float(sl/2), omega=float(np.pi/np.mean(np.diff(pk[:, 0]))), npeaks=int(len(pk)), window=list(win), rms_resid_log=float(np.std(pk[:, 1] - (sl*pk[:, 0] + ic))),
                peaks_t=[float(x) for x in pk[:, 0]], peaks_log=[float(x) for x in pk[:, 1]])


def growth_fit(t, amp, lo=-5.0, hi=-2.0):
    """slope of log amplitude where it lies between exp(lo) and exp(hi) of its first maximum (linear phase of an instability)"""
    la = np.log(np.maximum(amp, 1e-300)); imax = int(np.argmax(la)); sel = np.arange(imax)[(la[:imax] >= la[imax] + lo) & (la[:imax] <= la[imax] + hi)]
    if len(sel) < 8: return None
    sel = np.arange(sel[0], sel[-1]+1); sl, ic = np.polyfit(t[sel], la[sel], 1)
    return dict(gamma=float(sl), window=[float(t[sel[0]]), float(t[sel[-1]])], t_max=float(t[imax]), rms_resid_log=float(np.std(la[sel] - (sl*t[sel] + ic))))


def osc_fit(t, y, win, gs=np.linspace(0.02, 0.32, 61), ws=np.linspace(0.6, 1.6, 101)):
    """real mode coefficient y(t) ~ a exp(g t) + b cos(w t) + c sin(w t) on a window: a growing mode plus one oscillation.
    Grid search over (g, w) with linear least squares for (a, b, c), residual weighted by exp(-g t), then refinement."""
    sel = (t >= win[0]) & (t <= win[1])
    if sel.sum() < 20: return None
    tt, yy = t[sel], y[sel]
    def res(g, w):
        e = np.exp(g*tt); A = np.stack([e, np.cos(w*tt), np.sin(w*tt)], 1)/e[:, None]; c = np.linalg.lstsq(A, yy/e, rcond=None)[0]; return float(np.linalg.norm(A @ c - yy/e)/np.linalg.norm(yy/e))
    r, g, w = min((res(g, w), g, w) for g in gs for w in ws); dg, dw = gs[1]-gs[0], ws[1]-ws[0]
    for _ in range(40):
        for g2, w2 in ((g+dg, w), (g-dg, w), (g, w+dw), (g, w-dw)):
            r2 = res(g2, w2)
            if r2 < r: r, g, w = r2, g2, w2
        dg *= 0.7; dw *= 0.7
    return dict(gamma=float(g), omega_osc=float(w), rel_resid=float(r), window=list(win), at_edge=bool(w <= ws[0] + 1e-9 or w >= ws[-1] - 1e-9 or g >= gs[-1] - 1e-9))


def window_fit(t, amp, win):
    la = np.log(np.maximum(amp, 1e-300)); sel = (t >= win[0]) & (t <= win[1])
    if sel.sum() < 8: return None
    sl, ic = np.polyfit(t[sel], la[sel], 1); return dict(gamma=float(sl), window=list(win), rms_resid_log=float(np.std(la[sel] - (sl*t[sel] + ic))))


runs = {}
for fn in sorted(glob.glob(f'{R}/*.json')):
    tag = os.path.basename(fn)[:-5]
    if tag in ('theory', 'summary') or tag.startswith('rank_'): continue
    try: l = json.load(open(fn))
    except Exception: continue
    if 'steps' not in l or len(l['steps']) < 5: continue
    a = l['args']; s = l['steps']; t = np.array([r['t'] for r in s]); ee = np.array([r['ee'] for r in s]); md = np.array([[complex(*z) for z in r['modes']] for r in s])
    o = dict(tag=tag, test=a['test'], pert=a['pert'], alpha=a['alpha'], d=l['d'], N=l['N'], state=a['state'], layout=a['layout'] if a['state'] == 'tt' else None, dt=a['dt'],
             steps_done=len(s)-1, finished=bool(l.get('finished', False)), t_end=float(t[-1]), grid_points=l['grid_points'],
             mass_drift=float(max(abs(r['mass']/s[0]['mass'] - 1) for r in s)), etot_drift=float(max(abs(r['etot']/s[0]['etot'] - 1) for r in s)),
             l2_change=float(s[-1]['l2']/s[0]['l2'] - 1), mom_max=float(max(max(abs(m_) for m_ in r['mom']) for r in s)), sec_per_step=float(np.mean(l['sec'])) if l.get('sec') else None,
             sec_per_step_last=float(np.mean(l['sec'][-20:])) if l.get('sec') else None, peak_GB=float(max(l['peak_GB'])) if l.get('peak_GB') else None, wall=l.get('wall'))
    if a['state'] == 'tt':
        o.update(rank=a['rank'], chi_cap=a['chi'], eps=a['eps'], prec=a['prec'], chi_max=int(max(r['chi'] for r in s)), chi_end=int(s[-1]['chi']), params_max=int(max(r['params'] for r in s)), params_end=int(s[-1]['params']),
                 evals_mean=float(np.mean(l['evals'])) if l.get('evals') else None, evals_max=float(np.max(l['evals'])) if l.get('evals') else None, ic_err=l.get('ic_err'), ic_err_pert=l.get('ic_err_pert'),
                 compression=float(l['grid_points']/max(r['params'] for r in s)), err_vs_dense={str(r['step']): [r['err_vs_dense'], r['err_vs_dense_pert']] for r in s if 'err_vs_dense' in r}, ref=l.get('ref', a.get('ref')))
    else: o.update(numbers_stored=l['grid_points'])
    if a['test'] == 'landau' and a['alpha'] <= 0.05:
        th = TH[f'landau_k{a["k"]}']; o['theory'] = dict(gamma=th['gamma'], omega=th['omega']); o['fit'] = peak_fit(t, ee, LIN_WIN); o['fit_long'] = peak_fit(t, ee, (1.0, 30.0))
        if o['fit']: o['gamma_rel_err'] = float(o['fit']['gamma']/th['gamma'] - 1); o['omega_rel_err'] = float(o['fit']['omega']/th['omega'] - 1)
    elif a['test'] == 'landau':
        o['fit_decay'] = peak_fit(t, ee, STR_WIN1); o['fit_growth'] = peak_fit(t, ee, STR_WIN2)
    else:
        o['fit_modes'] = {}
        for i, m in enumerate(l['tracked_modes']):
            key = 'twostream_m' + ''.join(str(x) for x in (m + [0, 0])[:3]); small = a['alpha'] <= 1e-4; win = OB2_WIN if a['pert'] == 'ob2' else TSL_WIN
            g = window_fit(t, np.abs(md[:, i]), win) if small else growth_fit(t, np.abs(md[:, i]), lo=-4.0, hi=-1.5)
            if g and small and m[0] == 1: g['model'] = osc_fit(t, md[:, i].real, (10.0, win[1]))
            if g and key in TH: g['theory'] = TH[key]['gamma']; g['rel_err'] = float(g['gamma']/TH[key]['gamma'] - 1) if TH[key]['gamma'] > 0 else None
            o['fit_modes'][str(m)] = g
        o['fit_ee'] = growth_fit(t, ee, lo=-10.0, hi=-4.0)
        if o['fit_ee']: o['fit_ee']['gamma'] /= 2
    runs[tag] = o

# ---- train against the grid run of the same test (same d, pert, alpha, dt): electric-energy curves
for tag, o in runs.items():
    if o['state'] != 'tt': continue
    l = json.load(open(f'{R}/{tag}.json')); t = np.array([r['t'] for r in l['steps']]); ee = np.array([r['ee'] for r in l['steps']])
    for ref, q in runs.items():
        if q['state'] == 'dense' and '_f64' not in ref and all(q[k] == o[k] for k in ('test', 'pert', 'alpha', 'd', 'dt')) and (q['N'] == o['N'] or q['N'] == {1: 4096, 2: 128, 3: 32}[o['d']]):
            lr = json.load(open(f'{R}/{ref}.json')); er = np.array([r['ee'] for r in lr['steps']]); n = min(len(ee), len(er))
            if n < 5: continue
            key = 'ee_vs_grid_sameN' if q['N'] == o['N'] else 'ee_vs_grid_best'
            o[key] = dict(ref=ref, steps=n-1, rel_l2=float(np.linalg.norm(ee[:n] - er[:n])/np.linalg.norm(er[:n])), max_abs_log10_ratio=float(np.max(np.abs(np.log10(ee[:n]/er[:n])))),
                          max_abs_log10_ratio_t20=float(np.max(np.abs(np.log10(ee[:n]/er[:n]))[t[:n] <= 20.0])))
# ---- against the 1D grid solution at 4096^2: tests whose field is one-dimensional (x1, diag: EE_d = EE_1 Lx^d / L1) or a sum of 1D modes (linear sum: times d)
for tag, o in runs.items():
    ref = f'{"lin" if o["alpha"] <= 0.05 else "str"}_sum_d1_dense_N4096' if o['test'] == 'landau' else f'{"tsl" if o["alpha"] <= 1e-4 else "ts"}_sum_d1_dense_N4096'
    if o['d'] == 1 or ref not in runs or not (o['pert'] in ('x1', 'diag') or (o['pert'] == 'sum' and o['alpha'] <= 0.05)): continue
    l = json.load(open(f'{R}/{tag}.json')); lr = json.load(open(f'{R}/{ref}.json'))
    if abs(lr['args']['alpha'] - o['alpha']) > 1e-12 or lr['args']['dt'] != o['dt']: continue
    sc = l['Lx']**o['d']/lr['Lx']*(o['d'] if o['pert'] == 'sum' else 1); t = np.array([r['t'] for r in l['steps']]); ee = np.array([r['ee'] for r in l['steps']])/sc
    er = np.array([r['ee'] for r in lr['steps']]); n = min(len(ee), len(er))
    o['ee_vs_1d'] = dict(ref=ref, scale=float(sc), steps=n-1, rel_l2=float(np.linalg.norm(ee[:n] - er[:n])/np.linalg.norm(er[:n])), max_abs_log10_ratio_t20=float(np.max(np.abs(np.log10(ee[:n]/er[:n]))[t[:n] <= 20.0])),
                         max_abs_log10_ratio=float(np.max(np.abs(np.log10(ee[:n]/er[:n])))))
json.dump(dict(theory=TH, windows=dict(linear=LIN_WIN, strong_decay=STR_WIN1, strong_growth=STR_WIN2, twostream_small_amplitude=TSL_WIN), runs=runs), open(f'{R}/summary.json', 'w'), indent=1)

# ---- print
def f_(x, n=4): return '   -  ' if x is None else f'{x:.{n}f}'
print(f'{"run":44s} {"N":>5s} {"steps":>5s} {"gamma":>8s} {"omega":>7s} {"chi":>4s} {"stored":>9s} {"s/step":>7s} {"GB":>5s} {"err":>8s} {"dE":>8s}')
for tag, o in runs.items():
    if o['test'] == 'landau' and o['alpha'] <= 0.05: g, w = (o['fit'] or {}).get('gamma'), (o['fit'] or {}).get('omega')
    elif o['test'] == 'landau': g, w = (o['fit_decay'] or {}).get('gamma'), (o['fit_growth'] or {}).get('gamma')
    else: g = (list(o['fit_modes'].values())[0] or {}).get('gamma'); w = (o.get('fit_ee') or {}).get('gamma')
    e = list(o.get('err_vs_dense', {}).values()); e = e[-1][0] if e else None
    print(f'{tag:44s} {o["N"]:5d} {o["steps_done"]:5d} {f_(g):>8s} {f_(w):>7s} {o.get("chi_max", 0):4d} {o.get("params_max", o["grid_points"]):9.2e} {f_(o["sec_per_step"], 2):>7s} {f_(o["peak_GB"], 2):>5s} {("   -" if e is None else f"{e:.1e}"):>8s} {o["etot_drift"]:8.1e}')
