"""Extended Data figure of the b2d work stream: what Fig. 2 does not show.
Row 1  every grid baseline (seeds as dots), the same baselines on finer grids, peak memory
Row 2  the closure test with seeds: learned map against the best classical solver on the same coarse grid (32 and 64 points
       per side), and the forced flow against the number of training trajectories
Row 3  ablations of the operator: coarse grid, number of stages, splitting and head, area preservation
Row 4  training-set size, step length, and the per-flow scatter behind the means (vorticity and dye)
Reads results/b2d/*.json only. Panels whose runs are not finished say so, so the script works while the sweeps are going.
Panels are exported one by one to figs/panels/ and assembled into a flush 180 mm brick (see brick.py)."""
import re
from style import *
from brick import Brick
B2 = lambda n: J(f'b2d/{n}.json') or {}
T, E = B2('table_decay'), B2('eval_decay'); TC, EC, CL = B2('table_closure'), B2('eval_closure'), B2('closure'); K, EK = B2('table_kolmo'), B2('eval_kolmo')
TA, JC, DY, TD = B2('table_ablate'), B2('jac'), B2('dye_N4096'), B2('table_dye'); ST = {s: B2(f'table_ablate_st{s}') for s in (1, 2, 4, 8)}; INK = PAL['ink']
NS = [n for n in (256, 512, 1024, 2048, 4096) if f'N{n}_test' in T]; NL = [f'{n:,}' for n in NS]; GUT = 3.4
def row(n, k, tabs=(T, TC, TA)):
    for t in tabs:
        r = t.get(f'N{n}_test', {}).get('rows', {}).get(k)
        if r and 'one' in r: return r
    return {}
def seeds(ev, test, group, metric='one', step=None):
    """per-seed values (mean over flows) of one row of an evaluation file"""
    out = []
    for spec, r in sorted(ev.get(test, {}).get('models', {}).items()):
        if re.sub(r'_s\d+(?=$|@)', '', spec) == group and 'one' in r: out.append(float(np.mean(r['one'] if metric == 'one' else [q[(step or len(q))-1] for q in r['roll']])))
    return out
def perflow(ev, test, group, metric='one', step=16):
    """per-flow values, seeds averaged"""
    v = [r['one'] if metric == 'one' else [q[min(step, len(q))-1] for q in r['roll']] for spec, r in sorted(ev.get(test, {}).get('models', {}).items()) if re.sub(r'_s\d+(?=$|@)', '', spec) == group and 'one' in r]
    return np.mean(v, 0) if v else None
def pend(ax, s='runs in progress', x=0.04, y=0.95, ha='left'): note(ax, x, y, s, tone='slate', ha=ha, va='top')
def xres(ax): ax.set_xscale('log', base=2); plain_log(ax, 'x', NS, NL); ax.set_xlim(NS[0]/1.3, NS[-1]*1.3); ax.set_xlabel('Grid points per side')
def dots(ax, x, vals, col, jit=0.0, **kw):
    if len(vals): ax.plot(np.full(len(vals), x)*(1 + jit*np.linspace(-1, 1, len(vals))) if len(vals) > 1 else [x], vals, ls='none', marker='o', ms=1.7, mfc='white', mec=col, mew=0.45, zorder=6, **kw)
BASE = [('fnoS', 'FNO, small', C['fno'], '^', '-'), ('fnoSaug', 'FNO, small, with shifts', C['fno'], '<', '-.'), ('fnoL_lr3e-4', 'FNO, large', PAL['purple_lt'], 'v', '--'), ('fnoSmix', 'FNO, mixed resolution', PAL['purple_lt'], 'D', ':'),
        ('unet', 'U-Net', '#4A2350', 'P', '-'), ('fnoup64', 'Coarse FNO 64² + upsampling', PAL['slate'], 'X', '-'), ('fnoup128', 'Coarse FNO 128² + upsampling', PAL['slate_lt'], 'X', '--')]
OP = ('lag_Nc64_K4', 'Flow-map operator, 64²', C['learned'], 'o', '-')

# ================= row 1: grid baselines =================
H1 = 41.0; W1 = [62.0, 58.0, 174 - 2*GUT - 120.0]
# ---- a  every grid baseline at the training resolution, seeds as dots
fig = panel(W1[0], H1); ax = fig.add_subplot(); have = [b for b in BASE if row(256, b[0])]; op = row(256, OP[0])
for i, (k, lab, col, mk, ls) in enumerate(have):
    r = row(256, k)['one']; ax.barh(i, 100*r['mean'], xerr=100*r['sd'], color=col, height=0.62, edgecolor='white', linewidth=0.4, error_kw=dict(lw=0.6, capsize=1.2, ecolor=INK), zorder=3)
    sv = seeds(E, 'N256_test', k); ax.plot(100*np.array(sv), i + 0.2*np.linspace(-1, 1, len(sv)) if len(sv) > 1 else [i], ls='none', marker='o', ms=1.8, mfc='white', mec=INK, mew=0.4, zorder=6)
    ax.text(100*(r['mean'] + r['sd'])*1.12, i, (f"{100*r['mean']:.2f}" if r['mean'] < 0.01 else f"{100*r['mean']:.1f}") + (f"  ({r['n_seed']} seeds)" if r['n_seed'] > 1 else '  (1 seed)'), va='center', fontsize=5.3, color=INK)
ax.set_yticks(range(len(have))); ax.set_yticklabels([b[1].replace(' + ', '\n+ ').replace(', with', ',\nwith').replace(', mixed', ',\nmixed') for b in have]); ax.set_ylim(len(have) - 0.45, -1.25); ax.set_xscale('log'); ax.set_xlim(0.4, 400); plain_log(ax, 'x', [1, 3, 10, 30], ['1', '3', '10', '30'])
ax.set_xlabel('One-step error at 256 × 256 (%)'); grid(ax, 'x'); ax.tick_params(axis='y', length=0)
if op and have:
    ax.axvline(100*op['one']['mean'], color=C['learned'], lw=0.9, ls='--', zorder=2); best = min(have, key=lambda b: row(256, b[0])['one']['mean']); rb = row(256, best[0])['one']['mean']/op['one']['mean']
    ax.set_title(f'{best[1]} comes within {rb:.1f}× of the flow map' if rb < 2 else f'Best grid baseline is {rb:.0f}× above the flow map'); note(ax, 0.97, 0.965, f"flow-map operator {100*op['one']['mean']:.2f}% (dashed line)", tone='blue', ha='right')
else: ax.set_title('Grid baselines at 256 × 256'); pend(ax)
savepanel(fig, 'b2d_a_baselines')

# ---- b  the same baselines on finer grids and lower viscosity
fig = panel(W1[1], H1); ax = fig.add_subplot(); hs = []
for k, lab, col, mk, ls in [OP] + BASE:
    p = [(n, 100*row(n, k)['one']['mean'], 100*row(n, k)['one']['sd']) for n in NS if row(n, k)]
    if not p: continue
    p = np.array(p); ax.errorbar(p[:, 0], p[:, 1], yerr=p[:, 2], color=col, marker=mk, ls=ls, ms=3.0, elinewidth=0.5, capsize=1.1, lw=1.3 if k == OP[0] else 0.9, zorder=5 if k == OP[0] else 3); hs.append(Line2D([], [], color=col, marker=mk, ls=ls, ms=3.0, lw=0.9, label=lab.replace('Flow-map operator, 64²', 'Flow-map operator')))
    for n in NS:                                                       # out of memory on the 24 GB card with nothing else on it
        if T.get(f'N{n}_test', {}).get('rows', {}).get(k, {}).get('n_oom') and not row(n, k, (T,)): ax.plot([n], [70], marker='x', color=col, ms=3.4, mew=0.9, mec=col, zorder=6)
xres(ax); ax.set_yscale('log'); ax.set_ylim(0.12, 100); plain_log(ax, 'y', [1, 10, 100], ['1', '10', '100']); ax.set_ylabel('One-step error (%)'); grid(ax)
mx, fs = row(2048, 'fnoSmix'), row(2048, 'fnoS') or row(1024, 'fnoS')
ax.set_title('Mixed resolutions do not close the gap' if mx else 'Grid baselines degrade on finer grids')
if hs: fig.legend(handles=hs, loc='outside lower center', ncol=2, fontsize=5.2, handlelength=1.7, columnspacing=0.9)
n2 = max([n for n in NS if row(n, 'fnoS') and row(n, OP[0])], default=None)
if n2: note(ax, 0.04, 0.05, f"at {n2:,}²: FNO {100*row(n2, 'fnoS')['one']['mean']:.0f}%, operator {100*row(n2, OP[0])['one']['mean']:.1f}%", tone='slate', va='bottom')
savepanel(fig, 'b2d_b_resolution')

# ---- c  peak memory of one step
fig = panel(W1[2], H1); ax = fig.add_subplot(); hs = []
for k, lab, col, mk, ls in [OP, ('coarse64', 'Solver, 64²', C['solver'], 's', '-')] + [b for b in BASE if b[0] in ('fnoS', 'fnoL_lr3e-4', 'unet')]:
    p = [(n, row(n, k, (T,))['peak_mem_GB']) for n in NS if row(n, k, (T,))]
    if p: ax.loglog(*zip(*p), color=col, marker=mk, ls=ls, ms=3.0, lw=1.3 if k == OP[0] else 0.9); hs.append(Line2D([], [], color=col, marker=mk, ls=ls, ms=3.0, lw=0.9, label=lab.replace('Flow-map operator, 64²', 'Flow map').replace(', 64²', '')))
    for n in NS:
        if T.get(f'N{n}_test', {}).get('rows', {}).get(k, {}).get('n_oom') and not row(n, k, (T,)): ax.plot([n], [24], marker='x', color=col, ms=3.6, mew=1.0, mec=col, zorder=6)
ax.axhline(24, color=PAL['red'], lw=0.7, ls='--'); ax.text(NS[0]/1.2 if NS else 256, 27, '24 GB card', color=PAL['red'], fontsize=5.3, va='bottom', ha='left')
xres(ax); ax.set_ylim(0.02, 90); plain_log(ax, 'y', [0.1, 1, 10], ['0.1', '1', '10']); ax.set_ylabel('Peak memory per step (GB)'); grid(ax); ax.set_title('Memory of one step')
if hs: fig.legend(handles=hs, loc='outside lower center', ncol=3, fontsize=5.2, handlelength=1.5, columnspacing=0.8)
n4 = max([n for n in NS if row(n, OP[0], (T,))], default=None)
if n4: note(ax, 0.96, 0.05, f"operator at {n4:,}²\n{row(n4, OP[0], (T,))['peak_mem_GB']:.1f} GB", tone='blue', ha='right', va='bottom')
savepanel(fig, 'b2d_c_memory')

# ================= row 2: the closure test, with seeds =================
H2 = 43.0; W2 = [57.0, 57.0, 174 - 2*GUT - 114.0]
def ratio_seeds(test, group, sol, metric):
    """per-seed ratio of the learned error to the solver error (mean over flows of the per-flow ratio)"""
    m = EC.get(test, {}).get('models', {}); s = m.get(sol)
    if not s or 'one' not in s: return []
    get = lambda r: np.array(r['one']) if metric == 'one' else np.array([q[15] for q in r['roll']])
    return [float(np.mean(get(r)/get(s))) for spec, r in sorted(m.items()) if re.sub(r'_s\d+$', '', spec) == group and 'one' in r]
def closure_panel(Nc, name, W):
    fig = panel(W, H2); ax = fig.add_subplot(); sol = f'coarse{Nc}e'; hs = []; best = None
    rows = [(f'coarse{Nc}p', 'Solver, no damping', C['solver'], 's', '--'), (f'lag_Nc{Nc}_K4', 'Operator (256²)', PAL['blue_lt'], 'o', '-'), (f'mixRe_Nc{Nc}', 'Operator (3 viscosities)', C['learned'], 'o', '-'),
            (f'mixRe_Nc{Nc}_aug', 'Operator (3 viscosities, shifts)', C['learned'], 'D', ':'), (f'hybe512_Nc{Nc}', 'Corrected solver (512²)', PAL['blue_dk'], 's', '--'),
            (f'hybemix_Nc{Nc}', 'Corrected solver (3 viscosities)', C['learned'], 'P', '--'), (f'hybemix_Nc{Nc}_aug', 'Corrected solver (3 viscosities, shifts)', C['learned2'], 'X', '--'),
            (f'mixReBig_Nc{Nc}', 'Operator (720 flows)', '#0B2470', 'o', '-'), (f'hybeBig_Nc{Nc}', 'Corrected solver (720 flows)', '#0B2470', 'P', '--')]
    for k, lab, col, mk, ls in rows:
        p = []
        for n in NS:
            v = ratio_seeds(f'N{n}_test', k, sol, 'one')
            if v: p.append((n, np.mean(v))); dots(ax, n, v, col, jit=0.05)
            if v and n == 1024 and not k.startswith('coarse') and (best is None or np.mean(v) < best[0]): best = (float(np.mean(v)), lab, len(v))
        if p: ax.plot(*zip(*p), color=col, marker=mk, ls=ls, ms=3.0, lw=1.0, zorder=4); hs.append(Line2D([], [], color=col, marker=mk, ls=ls, ms=3.0, lw=0.9, label=lab))
    ax.axhline(1, color=INK, lw=0.7); ax.axhline(0.7, color=PAL['red'], lw=0.7, ls=':'); ax.text(NS[-1]*1.25 if NS else 4096, 0.7, '30% margin ', color=PAL['red'], fontsize=5.2, ha='right', va='top')
    xres(ax); ax.set_yscale('log'); ax.set_ylim(0.45, 4.2); plain_log(ax, 'y', [0.5, 0.7, 1, 2, 4], ['0.5', '0.7', '1', '2', '4']); ax.set_ylabel('One-step error ratio'); grid(ax)
    if hs: fig.legend(handles=hs, loc='outside lower center', ncol=2, fontsize=5.2, handlelength=1.7, columnspacing=0.8)
    if best:
        ax.set_title(f'{Nc}² grid, learning ' + ('passes the 30% margin' if best[0] <= 0.7 else 'gains less than 30%' if best[0] < 0.97 else 'does not beat damping'))
        note(ax, 0.04, 0.95, f'best learned at 1,024²: {best[0]:.2f} × solver\n{best[1]}, {best[2]} seed' + ('s' if best[2] > 1 else ''), tone='blue' if best[0] < 1 else 'coral')
    else: ax.set_title(f'Closure test on the {Nc}² grid'); pend(ax, 'mixed-Re runs in progress')
    savepanel(fig, name)
closure_panel(32, 'b2d_d_closure32', W2[0]); closure_panel(64, 'b2d_e_closure64', W2[1])

# ---- f  forced flow against the number of training trajectories
fig = panel(W2[2], H2); ax = fig.add_subplot(); kr = K.get('N256_test', {}).get('rows', {}); hs = []; last = {}
for Nc, col, mk, ls in ((64, C['learned'], 'o', '-'), (32, PAL['blue_lt'], 's', '-')):
    p = []
    for n in (6, 20, 40, 80, 160):
        v = seeds(EK, 'N256_test', f'kol_Nc{Nc}_n{n}')
        if v: p.append((n, 100*np.mean(v))); dots(ax, n, 100*np.array(v), col, jit=0.06); last[Nc] = (n, 100*np.mean(v), len(v))
    if p: ax.plot(*zip(*p), color=col, marker=mk, ls=ls, ms=3.0, lw=1.1, zorder=4); hs.append(Line2D([], [], color=col, marker=mk, ls=ls, ms=3.0, lw=0.9, label=f'Operator, {Nc}²'))
    v = seeds(EK, 'N256_test', f'kolhybef_Nc{Nc}_n80') or seeds(EK, 'N256_test', f'kolhybe_Nc{Nc}_n80')
    if v: ax.plot([80*1.22], [100*np.mean(v)], marker='P' if Nc == 64 else 'X', color=C['learned'], ms=3.4, ls='none', zorder=5); hs.append(Line2D([], [], color=C['learned'], marker='P' if Nc == 64 else 'X', ls='none', ms=3.2, label=f'Corrected solver, {Nc}²'))
pf = 'coarse64pf' in kr and 'one' in kr['coarse64pf']          # solver with the forcing integrated along the path, the fair baseline
for key, col, ls, lab in ((('coarse64pf', C['solver'], '-', 'Solver, 64²'), ('coarse64ef', C['solver'], '--', 'Damped solver, 64²'), ('coarse32ef', C['solver2'], '--', 'Damped solver, 32²'), ('coarse64p', C['frozen'], ':', 'Two-point forcing, 64²')) if pf else
                          (('coarse64p', C['solver'], '-', 'Solver, 64²'), ('coarse64e', C['solver'], '--', 'Damped solver, 64²'), ('coarse32e', C['solver2'], '--', 'Damped solver, 32²'), ('coarse32p', C['solver2'], '-', 'Solver, 32²'))):
    if key in kr and 'one' in kr[key]: ax.axhline(100*kr[key]['one']['mean'], color=col, ls=ls, lw=0.9, zorder=2); hs.append(Line2D([], [], color=col, ls=ls, lw=0.9, label=lab))
ax.set_xscale('log'); plain_log(ax, 'x', [6, 20, 40, 80, 160], ['6', '20', '40', '80', '160']); ax.set_xlim(4.5, 215); ax.set_yscale('log'); ax.set_ylim(0.7, 9); plain_log(ax, 'y', [1, 2, 3, 5], ['1', '2', '3', '5'])
ax.set_xlabel('Training trajectories'); ax.set_ylabel('One-step error (%)'); grid(ax)
if hs: fig.legend(handles=hs, loc='outside lower center', ncol=2, fontsize=5.2, handlelength=1.6, columnspacing=0.8)
sref = min([kr[k]['one']['mean']*100 for k in ('coarse64ef', 'coarse64pf', 'coarse64e', 'coarse64p', 'coarse64') if k in kr and 'one' in kr[k]], default=None)
if 64 in last and sref:
    ax.set_title('Forced flow, data ' + ('pass' if last[64][1] < 0.97*sref else 'do not pass') + ' the solver'); note(ax, 0.96, 0.95, f'{last[64][0]} trajectories: {last[64][1]:.2f}%\nbest 64² solver: {sref:.2f}%', tone='blue' if last[64][1] < sref else 'coral', ha='right')
else: ax.set_title('Forced flow against training-set size'); pend(ax)
savepanel(fig, 'b2d_f_forced_size')

# ================= row 3: ablations of the operator =================
H3 = 40.0; W4 = (174 - 3*GUT)/4
def ablate_lines(ax, xs, key, solkey=None, tests=((256, '-', 'o'), (1024, '--', 's'))):
    hs = []; ok = False
    for n, ls, mk in tests:
        p = [(x, 100*row(n, key(x))['one']['mean'], 100*row(n, key(x))['one']['sd_seed']) for x in xs if row(n, key(x))]
        if p: p = np.array(p); ax.errorbar(p[:, 0], p[:, 1], yerr=p[:, 2], color=C['learned'], marker=mk, ls=ls, ms=3.0, lw=1.1, elinewidth=0.5, capsize=1.1, zorder=4); ok = True; hs.append(Line2D([], [], color=C['learned'], marker=mk, ls=ls, ms=3.0, lw=0.9, label=f'Operator, {n:,}²'))
        for x in xs: dots(ax, x, 100*np.array(seeds(B2('eval_ablate') or EC, f'N{n}_test', key(x)) or seeds(EC, f'N{n}_test', key(x)) or seeds(E, f'N{n}_test', key(x))), C['learned'], jit=0.04)
        if solkey:
            q = [(x, 100*row(n, solkey(x))['one']['mean']) for x in xs if row(n, solkey(x))]
            if q: ax.plot(*zip(*q), color=C['solver'], marker=mk, ls=ls, ms=2.8, lw=0.9, zorder=3); hs.append(Line2D([], [], color=C['solver'], marker=mk, ls=ls, ms=2.8, lw=0.9, label=f'Solver, {n:,}²'))
    return hs, ok
# ---- g  coarse reading grid
fig = panel(W4, H3); ax = fig.add_subplot(); hs, ok = ablate_lines(ax, [16, 32, 64, 128], lambda c: f'lag_Nc{c}_K4', lambda c: f'coarse{c}')
ax.set_xscale('log', base=2); plain_log(ax, 'x', [16, 32, 64, 128], ['16', '32', '64', '128']); ax.set_xlim(12.5, 165); ax.set_yscale('log'); ax.set_ylim(0.2, 30); plain_log(ax, 'y', [0.3, 1, 3, 10], ['0.3', '1', '3', '10']); ax.set_xlabel('Coarse grid points per side'); ax.set_ylabel('One-step error (%)'); grid(ax)
a32, a128 = row(256, 'lag_Nc32_K4'), row(256, 'lag_Nc128_K4'); ax.set_title('A 64² reading grid is enough' if a128 else 'Coarse reading grid')
if hs: fig.legend(handles=hs, loc='outside lower center', ncol=2, fontsize=5.2, handlelength=1.7, columnspacing=0.8)
if a128 and row(256, 'lag_Nc64_K4'): note(ax, 0.96, 0.95, f"256²: 64² grid {100*row(256, 'lag_Nc64_K4')['one']['mean']:.2f}%\n128² grid {100*a128['one']['mean']:.2f}%", tone='blue', ha='right')
elif not ok: pend(ax)
savepanel(fig, 'b2d_g_grid')
# ---- h  number of composed stages
fig = panel(W4, H3); ax = fig.add_subplot(); hs, ok = ablate_lines(ax, [1, 2, 4, 8], lambda k: f'lag_Nc64_K{k}')
ax.set_xscale('log', base=2); plain_log(ax, 'x', [1, 2, 4, 8], ['1', '2', '4', '8']); ax.set_xlim(0.8, 10); ax.set_yscale('log'); ax.set_ylim(0.4, 4); plain_log(ax, 'y', [0.5, 1, 2], ['0.5', '1', '2']); ax.set_xlabel('Stages composed in one step'); ax.set_ylabel('One-step error (%)'); grid(ax)
k1, k4 = row(256, 'lag_Nc64_K1'), row(256, 'lag_Nc64_K4'); ax.set_title('Two stages already suffice' if k1 and row(256, 'lag_Nc64_K2') and row(256, 'lag_Nc64_K2')['one']['mean'] < 1.05*k4['one']['mean'] else 'Stages composed in one step')
if hs: fig.legend(handles=hs, loc='outside lower center', ncol=2, fontsize=5.2, handlelength=1.7, columnspacing=0.8)
if k1 and k4: note(ax, 0.96, 0.95, f"256²: one stage {100*k1['one']['mean']:.2f}%\nfour stages {100*k4['one']['mean']:.2f}%", tone='blue', ha='right')
elif not (k1 or row(256, 'lag_Nc64_K2') or row(256, 'lag_Nc64_K8')): pend(ax)
savepanel(fig, 'b2d_h_stages')
# ---- i  splitting and head: error
VAR = [('lag_Nc64_K4', 'Strang\n(ref.)'), ('lag_Nc64_K4_lie', 'Lie'), ('lag_Nc64_K4_vel', 'Free\nvelocity'), ('lag_Nc64_K4_disp', 'Free\ndispl.')]
fig = panel(W4, H3); ax = fig.add_subplot(); got = 0
for i, (k, lab) in enumerate(VAR):
    for n, off, col in ((256, -0.19, C['learned']), (1024, 0.19, PAL['blue_lt'])):
        r = row(n, k)
        if r: ax.bar(i + off, 100*r['one']['mean'], yerr=100*r['one']['sd_seed'], width=0.36, color=col, edgecolor='white', linewidth=0.4, error_kw=dict(lw=0.6, capsize=1.1, ecolor=INK), zorder=3); got += i > 0
ax.set_xticks(range(4)); ax.set_xticklabels([v[1] for v in VAR], fontsize=5.3); ax.tick_params(axis='x', length=0); ax.set_ylabel('One-step error (%)'); grid(ax); ax.set_ylim(0, 1.75*100*max([row(1024, v[0])['one']['mean'] for v in VAR if row(1024, v[0])] or [0.012]))
fig.legend(handles=[Rectangle((0, 0), 1, 1, fc=C['learned'], label='256 × 256'), Rectangle((0, 0), 1, 1, fc=PAL['blue_lt'], label='1,024 × 1,024')], loc='outside lower center', ncol=2, fontsize=5.2, handlelength=1.0, columnspacing=1.0)
ax.set_title('Splitting and form of the map')
if got: r0, rl = row(256, VAR[0][0]), row(256, VAR[1][0]); note(ax, 0.04, 0.95, f"256²: Strang {100*r0['one']['mean']:.2f}%" + (f", Lie {100*rl['one']['mean']:.2f}%" if rl else ''), tone='blue')
else: pend(ax, x=0.96, ha='right')
savepanel(fig, 'b2d_i_variants')
# ---- j  area preservation of the map of one step
fig = panel(W4, H3); ax = fig.add_subplot(); items = [('lag_Nc64_K4', 'Stream\nfn.', C['learned']), ('lag_Nc64_K4_vel', 'Free\nvel.', C['learned2']), ('lag_Nc64_K4_disp', 'Free\ndispl.', PAL['blue_lt']), ('coarse64', 'Solver\n64²', C['solver']), ('lag0', 'Frozen\nflow', C['frozen'])]
jv = {}
for k, lab, col in items:
    v = [100*r['mean_abs_dev'] for m, r in JC.items() if re.sub(r'_s\d+$', '', m) == k]
    if v: jv[k] = (np.mean(v), v)
for i, (k, lab, col) in enumerate(items):
    if k in jv: ax.bar(i, jv[k][0], width=0.62, color=col, edgecolor='white', linewidth=0.4, zorder=3); ax.plot(i + 0.16*np.linspace(-1, 1, len(jv[k][1])) if len(jv[k][1]) > 1 else [i], jv[k][1], ls='none', marker='o', ms=1.8, mfc='white', mec=INK, mew=0.4, zorder=6)
ax.set_xticks(range(len(items))); ax.set_xticklabels([q[1] for q in items], fontsize=5.3); ax.tick_params(axis='x', length=0); ax.set_ylabel('Mean |det − 1| of the map (%)'); grid(ax)
if jv: ax.set_ylim(0, 1.5*max(v[0] for v in jv.values()))
ax.set_title('Stream functions keep area' if 'lag_Nc64_K4_disp' in jv and jv['lag_Nc64_K4_disp'][0] > 1.5*jv['lag_Nc64_K4'][0] else 'Area change in one step')
if 'lag_Nc64_K4' in jv: note(ax, 0.96, 0.95, f"stream functions {jv['lag_Nc64_K4'][0]:.2f}%" + (f"\nfree displacement {jv['lag_Nc64_K4_disp'][0]:.2f}%" if 'lag_Nc64_K4_disp' in jv else ''), tone='blue', ha='right')
else: pend(ax)
savepanel(fig, 'b2d_j_area')

# ================= row 4: data, step length, per-flow scatter =================
H4 = 41.0
# ---- k  number of training trajectories (decaying turbulence, 60 epochs each): error after 16 steps against the solvers on the same 64^2 grid
fig = panel(W4, H4); ax = fig.add_subplot(); hs = []; NT = [12, 24, 48, 96, 192, 384]
for n, ls, mk in ((256, '-', 'o'), (1024, '--', 's')):
    p = [(x, 100*row(n, f'lag_Nc64_K4_n{x}')['roll16']['mean'], 100*row(n, f'lag_Nc64_K4_n{x}')['roll16'].get('sd_seed', 0.0)) for x in NT if row(n, f'lag_Nc64_K4_n{x}') and 'roll16' in row(n, f'lag_Nc64_K4_n{x}')]
    if p: p = np.array(p); ax.errorbar(p[:, 0], p[:, 1], yerr=p[:, 2], color=C['learned'], marker=mk, ls=ls, ms=3.0, lw=1.1, elinewidth=0.5, capsize=1.1, zorder=4); pass
    for k, col, lab in (('coarse64', C['solver'], 'Solver 64²'), ('coarse64e', C['solver2'], 'Damped solver 64²')):
        if row(n, k) and 'roll16' in row(n, k): ax.axhline(100*row(n, k)['roll16']['mean'], color=col, ls=ls, lw=0.9, zorder=2)
ax.set_xscale('log', base=2); plain_log(ax, 'x', [12, 48, 192], ['12', '48', '192']); ax.set_xlim(9.5, 480); ax.set_yscale('log'); ax.set_ylim(2.5, 70); plain_log(ax, 'y', [3, 10, 30], ['3', '10', '30']); ax.set_xlabel('Training trajectories'); ax.set_ylabel('Error after 16 steps (%)'); grid(ax)
ax.set_title('More data passes the plain solver')
hs = [Line2D([], [], color=C['learned'], marker='o', ms=3.0, label='Operator'), Line2D([], [], color=C['solver'], lw=0.9, label='Solver 64²'), Line2D([], [], color=C['solver2'], lw=0.9, label='Damped 64²'), Line2D([], [], color=INK, ls='-', lw=0.9, label='256²'), Line2D([], [], color=INK, ls='--', lw=0.9, label='1,024²')]
fig.legend(handles=hs, loc='outside lower center', ncol=3, fontsize=5.3, handlelength=1.6, columnspacing=0.7)
q = row(256, 'lag_Nc64_K4_n384')
if q and 'roll16' in q: note(ax, 0.96, 0.95, f"256²: 384 give {100*q['roll16']['mean']:.1f}%\nsolver 64²: {100*row(256, 'coarse64')['roll16']['mean']:.1f}%", tone='blue', ha='right')
savepanel(fig, 'b2d_k_trainsize')
# ---- l  step length
fig = panel(W4, H4); ax = fig.add_subplot(); hs = []; sl = {}
for key, col, mk, lab in (('lag_Nc64_K4_st', C['learned'], 'o', 'Flow-map operator'), ('coarse64', C['solver'], 's', 'Solver, 64²'), ('lag0', C['frozen'], 'D', 'Frozen flow')):
    p = []
    for s in (1, 2, 4, 8):
        r = ST[s].get('N256_test', {}).get('rows', {}).get(key + (str(s) if key.endswith('_st') else ''))
        if r and 'one' in r and (key != 'lag_Nc64_K4_st' or r['one']['n_seed'] >= 1): p.append((0.25*s, 100*r['one']['mean'], 100*r['one']['sd']))
    if p: p = np.array(p); ax.errorbar(p[:, 0], p[:, 1], yerr=p[:, 2], color=col, marker=mk, ms=3.0, lw=1.1, elinewidth=0.5, capsize=1.1); hs.append(Line2D([], [], color=col, marker=mk, ms=3.0, lw=0.9, label=lab)); sl[key] = p
ax.set_xscale('log', base=2); plain_log(ax, 'x', [0.25, 0.5, 1, 2], ['0.25', '0.5', '1', '2']); ax.set_xlim(0.2, 2.5); ax.set_yscale('log'); ax.set_ylim(0.1, 100); plain_log(ax, 'y', [0.1, 1, 10, 100], ['0.1', '1', '10', '100']); ax.set_xlabel('Step length (turnover times)'); ax.set_ylabel('One-step error at 256² (%)'); grid(ax)
ax.set_title('Step length')
if hs: fig.legend(handles=hs, loc='outside lower center', ncol=2, fontsize=5.2, handlelength=1.7, columnspacing=0.8)
if 'lag_Nc64_K4_st' in sl and len(sl['lag_Nc64_K4_st']) > 1: p = sl['lag_Nc64_K4_st']; note(ax, 0.04, 0.95, f'step {p[0, 0]:g}: {p[0, 1]:.2f}%\nstep {p[-1, 0]:g}: {p[-1, 1]:.1f}%', tone='blue')
else: pend(ax)
savepanel(fig, 'b2d_l_steplength')
# ---- m  per-flow scatter: operator against the 64^2 solver, one step and sixteen steps
fig = panel(W4, H4); ax = fig.add_subplot(); cols = dict(zip((256, 512, 1024, 2048, 4096), ('#BFD3FB', '#7EA3F2', '#3B6FE0', '#1D4ED8', '#0B2470'))); wins = tot = wr = 0
for n in NS:
    for metric, mk, fill in (('one', 'o', True), ('roll', 's', False)):
        a, b = perflow(E, f'N{n}_test', 'lag_Nc64_K4', metric), perflow(E, f'N{n}_test', 'coarse64', metric)
        if a is None or b is None: continue
        ax.plot(100*b, 100*a, ls='none', marker=mk, ms=2.6, mfc=cols[n] if fill else 'white', mec=cols[n], mew=0.5, zorder=4)
        if metric == 'one': wins += int((a < b).sum()); tot += len(a)
        else: wr += int((a < b).sum())
ax.plot([0.2, 60], [0.2, 60], color=INK, lw=0.6, zorder=2); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(0.3, 50); ax.set_ylim(0.3, 50); plain_log(ax, 'x', [1, 10], ['1', '10']); plain_log(ax, 'y', [1, 10], ['1', '10'])
ax.set_xlabel('Error of the 64² solver (%)'); ax.set_ylabel('Error of the operator (%)'); grid(ax, 'both'); ax.set_title('Operator wins one step only' if tot and wins > tot/2 and wr < tot/2 else 'Operator against solver')
fig.legend(handles=[Line2D([], [], ls='none', marker='o', ms=2.8, mfc=cols[n], mec=cols[n], label=f'{n:,}²') for n in NS] + [Line2D([], [], ls='none', marker='o', ms=2.8, mfc=INK, mec=INK, label='1 step'), Line2D([], [], ls='none', marker='s', ms=2.8, mfc='white', mec=INK, label='16 steps')],
           loc='outside lower center', ncol=4, fontsize=5.2, handletextpad=0.2, columnspacing=0.7)
if tot: note(ax, 0.04, 0.95, f'operator better on\n{wins} of {tot} flows (1 step)\n{wr} of {tot} (16 steps)', tone='blue')
savepanel(fig, 'b2d_m_perflow')
# ---- n  per-flow scatter of the dye front (4,096 x 4,096, after 16 steps)
fig = panel(W4, H4); ax = fig.add_subplot(); fl = DY.get('flows', {}); mks = dict(disk='o', stripes='s', blobs='^'); wins = tot = 0
for f_, d in fl.items():
    for ic, r in d['ics'].items():
        a = np.mean([v[-1] for m, v in r['shift'].items() if m.startswith('lag_Nc64_K4_s')]); b = r['shift']['coarse64'][-1]; wins += a < b; tot += 1
        ax.plot([b], [a], ls='none', marker=mks.get(ic, 'o'), ms=2.8, mfc=C['learned'], mec='white', mew=0.3, zorder=4)
ax.plot([0.5, 10], [0.5, 10], color=INK, lw=0.6, zorder=2); ax.set_xlim(1.2, 4.2); ax.set_ylim(1.2, 4.2); ax.set_xlabel('Front shift, 64² solver (cells)'); ax.set_ylabel('Front shift, operator (cells)'); grid(ax, 'both'); ax.set_title('Solver maps track dye better' if tot and wins < tot/2 else 'Dye front, flow by flow')
fig.legend(handles=[Line2D([], [], ls='none', marker=m, ms=2.8, mfc=C['learned'], mec='white', label={'disk': 'Disc', 'stripes': 'Stripes', 'blobs': 'Six discs'}[k]) for k, m in mks.items()], loc='outside lower center', ncol=3, fontsize=5.2, handletextpad=0.2, columnspacing=0.8)
if tot: note(ax, 0.96, 0.05, f'solver better on\n{tot - wins} of {tot} cases', tone='coral' if wins < tot/2 else 'blue', ha='right', va='bottom')
else: pend(ax)
savepanel(fig, 'b2d_n_dye')

B = Brick('fig_b2d'); B.row([('a', 'b2d_a_baselines'), ('b', 'b2d_b_resolution'), ('c', 'b2d_c_memory')], gutter=GUT, gap=3.0)
B.row([('d', 'b2d_d_closure32'), ('e', 'b2d_e_closure64'), ('f', 'b2d_f_forced_size')], gutter=GUT, gap=3.0)
B.row([('g', 'b2d_g_grid'), ('h', 'b2d_h_stages'), ('i', 'b2d_i_variants'), ('j', 'b2d_j_area')], gutter=GUT, gap=3.0)
B.row([('k', 'b2d_k_trainsize'), ('l', 'b2d_l_steplength'), ('m', 'b2d_m_perflow'), ('n', 'b2d_n_dye')], gutter=GUT, gap=3.0); B.render()
import pymupdf
print('panel scales:', ' '.join(f"{p.label}:{p.w_mm*72/25.4/pymupdf.open(str(p.pdf_path))[0].rect.width:.3f}" for p in B.pl))
