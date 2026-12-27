"""Extended Data Fig. 3 of the paper: tests of the displacement rule, and costs.
a  displacement over step times unresolved velocity against the step;  b  added error over displacement times inverse gradient
length against the added error;  c  one-step error against the coarse grid for three spectra;  d  displacement of the dye front in
box lengths on three grids;  e  forced turbulence,  f  time of one step (panels of fig2.py);  g  equal cost on 1,024 x 1,024 points.
Data: results/rule/rule2.json, results/e2e/e2e_N*.json, results/rule/eq_N1024*.json. Run fig2.py first."""
import numpy as np, os, glob, math
from style import *
from brick import Brick
for f_ in glob.glob(os.path.join(PANELS, 'rule_*.pdf')): os.remove(f_)
D = J('rule/rule2.json'); LEG = dict(fontsize=5.4, handlelength=1.5, labelspacing=0.16, borderaxespad=0.1); SOL, SOL2, OP, FRZ, INK = C['solver'], C['solver2'], C['learned'], C['frozen'], C['grid']; m = lambda x: float(np.mean(x))
NCC = {16: '#F3C4B1', 32: '#E8946F', 64: '#D96B43', 128: '#A8401F', 256: '#5E1F0C'}; MK = {'N256_kp6': 'o', 'N1024_kp6': 's', 'N1024_kp12': '^', 'N1024_kp24': 'D'}
LAB = {'N256_kp6': 'Peak 6', 'N1024_kp6': 'Peak 6, fine', 'N1024_kp12': 'Peak 12', 'N1024_kp24': 'Peak 24'}
rows = []
for test, o in D.items():
    for st, r in o['runs'].items():
        fl, kw = m(r['floor']), m(r['kw'])
        for k, v in r.items():
            if not isinstance(v, dict) or 'err' not in v or not k.startswith('coarse'): continue
            Nc = int(k[6:-1]); e, dl = m(v['err']), m(v['delta']); rows.append(dict(test=test, tau=r['tau'], Nc=Nc, err=e, floor=fl, delta=dl, kw=kw, ug=m(r['ugt'][str(Nc)]), ex=math.sqrt(max(e*e - fl*fl, 0.0))))
sol = [q for q in rows if q['ex'] > 2*q['floor']]; W4 = (174 - 3*3.4)/4; H = 44.0

# every combination of the rule test (b2d_rule.py, tag rule4); criteria as in fig_law.py
R4 = J('rule/rule4.json'); MK4 = {'N256_kp6': 'o', 'N1024_kp6': 's', 'N1024_kp12': '^', 'N1024_kp24': 'D', 'N1024_s53': 'v', 'N512_kolmo': 'P'}; KP4 = {'N256_kp6': 6, 'N1024_kp6': 6, 'N1024_kp12': 12, 'N1024_kp24': 24, 'N1024_s53': 6, 'N512_kolmo': 4}
LAB4 = {'N256_kp6': 'Peak 6', 'N1024_kp6': 'Peak 6, fine', 'N1024_kp12': 'Peak 12', 'N1024_kp24': 'Peak 24', 'N1024_s53': 'Slope \u22125/3', 'N512_kolmo': 'Forced'}; r4 = []
for test, o in R4.items():
    for st, r in o['runs'].items():
        fl, kw, wr, ur = (m(r[k]) for k in ('floor', 'kw', 'wrms', 'urms'))
        for Nc in (16, 32, 64, 128, 256):
            k = f'coarse{Nc}p'
            if k not in r or Nc >= o['N']: continue
            e, dl, ug, ue = m(r[k]['err']), m(r[k]['delta']), m(r['ugt'][str(Nc)]), m(r['uest'][str(Nc)])
            r4.append(dict(test=test, tau=r['tau'], tw=r['tau']*wr, Nc=Nc, err=e, floor=fl, delta=dl, kw=kw, ug=ug, frac=ug/ur, est=ue/ug, forced=r['forced'], ex=math.sqrt(max(e*e - fl*fl, 0.0))))

# ---- a  ratio of the displacement to step times unresolved velocity against the step in turnover times
fig = panel(W4, H); ax = fig.add_subplot(); ax.axhline(1, color=PAL['slate_lt'], lw=0.8, zorder=1); ax.axvline(0.5, color=PAL['slate_lt'], lw=0.6, ls=':', zorder=1)
for q in r4:
    if q['frac'] < 0.001: continue                                             # off the scale: other errors of the solver exceed the product
    y = q['delta']/(q['tau']*q['ug'])
    if q['frac'] < 0.01: ax.plot([q['tw']], [y], marker=MK4[q['test']], color=PAL['slate_xlt'], ms=2.8, ls='none', zorder=2, mec=PAL['slate_lt'], mew=0.3)
    else: ax.plot([q['tw']], [y], marker=MK4[q['test']], color=NCC[q['Nc']], ms=3.2, ls='none', zorder=4)
ax.set_xscale('log'); plain_log(ax, 'x', [0.1, 0.3, 1, 3], ['0.1', '0.3', '1', '3']); ax.set_xlim(0.09, 4.6); ax.set_ylim(0.8, 3.7); grid(ax)
ax.set_xlabel('Step (turnover times)'); ax.set_ylabel('$\\delta\\,/\\,\\tau u_>$')
h1 = [Line2D([], [], marker='o', color=NCC[n], ls='none', ms=3.2) for n in (16, 32, 64, 128, 256)] + [Line2D([], [], marker='o', color=PAL['slate_xlt'], ls='none', ms=2.8, mec=PAL['slate_lt'], mew=0.3)]
l1 = ax.legend(h1, ['16', '32', '64', '128', '256', 'below 1%'], title='Solver grid side', title_fontsize=5.0, loc='upper left', ncol=2, columnspacing=0.6, **{**LEG, 'fontsize': 5.0}); ax.add_artist(l1)
ax.legend([Line2D([], [], marker=MK4[t], color=PAL['axis'], ls='none', ms=3.0) for t in MK4], [LAB4[t] for t in MK4], loc='upper left', bbox_to_anchor=(0.0, 0.66), ncol=2, columnspacing=0.6, **{**LEG, 'fontsize': 5.0}); ax.set_title('Displacement rule'); savepanel(fig, 'rule_a_ratio')

# ---- b  added error over displacement times inverse gradient length: vorticity and the dye on three grids
sol4 = [q for q in r4 if not q['forced'] and q['ex'] > 2*q['floor']]; fig = panel(W4, H); ax = fig.add_subplot()
for q in sol4: ax.plot([100*q['ex']], [q['ex']/(q['delta']*q['kw'])], marker=MK4[q['test']], color=NCC[q['Nc']], ms=3.2, ls='none', zorder=4)
for n in (1024, 4096, 16384):
    o = J(f'e2e/one_N{n}.json')
    for rr in (o['res'] if o else []):
        for k, v in rr['models'].items():
            if k.startswith('coarse'): ax.plot([100*v['err']], [v['err']/(v['delta']*rr['kc'])], marker='s', color=PAL['blue'], ms=3.0, ls='none', zorder=5, mec='white', mew=0.3)
ax.axhline(1/math.sqrt(2), color=PAL['slate_lt'], lw=0.8, ls='--', zorder=1); ax.text(110, 0.725, 'random direction', fontsize=5.3, color=PAL['muted'], va='bottom', ha='right')
ax.set_xscale('log'); plain_log(ax, 'x', [1, 10, 100], ['1', '10', '100']); ax.set_xlim(0.3, 120); ax.set_ylim(0, 0.9); grid(ax); ax.set_xlabel('Error added to the field (%)'); ax.set_ylabel('Added error$\\,/\\,\\delta k_c$')
ax.legend([Line2D([], [], marker='o', color=NCC[64], ls='none', ms=3.2), Line2D([], [], marker='s', color=PAL['blue'], ls='none', ms=3.0)], ['Vorticity', 'Dye, three grids'], loc='lower left', **LEG); ax.set_title('Error of the field'); savepanel(fig, 'rule_b_alpha')

# ---- c  one-step error against the coarse grid, step of half a turnover time, 1,024 x 1,024 points
fig = panel(W4, H); ax = fig.add_subplot(); KC = {6: SOL2, 12: SOL, 24: '#7A2E17'}
for kp in (6, 12, 24):
    r = D[f'N1024_kp{kp}']['runs']['4']; ns = [n for n in (16, 32, 64, 128, 256) if f'coarse{n}p' in r]; ax.plot(ns, [100*m(r[f'coarse{n}p']['err']) for n in ns], marker='s', color=KC[kp], label=f'Peak {kp}', zorder=4)
    ax.axhline(100*m(r['floor']), color=KC[kp], lw=0.7, ls=':', zorder=2); ax.plot([64], [100*m(r['operator']['err'])], marker='o', color=OP, ms=4.6, ls='none', zorder=6, mec='white', mew=0.5)
ax.set_xscale('log', base=2); ax.set_yscale('log'); plain_log(ax, 'x', [16, 32, 64, 128, 256], ['16', '32', '64', '128', '256']); plain_log(ax, 'y', [0.1, 1, 10], ['0.1', '1', '10']); ax.set_ylim(0.08, 60); grid(ax)
ax.set_xlabel('Solver grid points per side'); ax.set_ylabel('One-step error (%)'); h, l = ax.get_legend_handles_labels(); h += [Line2D([], [], marker='o', color=OP, ls='none', ms=4.4), Line2D([], [], color=PAL['axis'], lw=0.7, ls=':')]; l += ['Operator', 'Map of the simulation']
ax.legend(h, l, loc='upper right', **LEG); ax.set_title('How coarse the flow may be'); savepanel(fig, 'rule_c_grid')

# ---- d  the unresolved velocity estimated from the retained modes alone, over its true value, against the cut-off in units of the spectral peak
fig = panel(W4, H); ax = fig.add_subplot(); ax.axhline(1, color=PAL['slate_lt'], lw=0.8, zorder=1); ax.axvline(2, color=PAL['slate_lt'], lw=0.6, ls=':', zorder=1)
for q in r4:
    if q['frac'] >= 0.01: ax.plot([q['Nc']/2/KP4[q['test']]], [q['est']], marker=MK4[q['test']], color=NCC[q['Nc']], ms=3.4, ls='none', zorder=4)
ax.set_xscale('log', base=2); ax.set_yscale('log'); plain_log(ax, 'x', [0.5, 1, 2, 4, 8, 16, 32], ['1/2', '1', '2', '4', '8', '16', '32']); plain_log(ax, 'y', [1, 10, 100, 1000], ['1', '10', '100', '1,000']); ax.set_xlim(0.28, 40); ax.set_ylim(0.4, 3000); grid(ax)
ax.set_xlabel('Cut-off / peak wavenumber'); ax.set_ylabel('Estimated / true $u_>$'); ax.legend([Line2D([], [], marker=MK4[t], color=PAL['axis'], ls='none', ms=3.2) for t in MK4], [LAB4[t] for t in MK4], loc='upper right', **{**LEG, 'fontsize': 5.2}); ax.set_title('Blind estimate'); savepanel(fig, 'rule_d_blind')

# ---- e, f  free rollouts of the dye for 40 time units on 4,096 x 4,096 points (dye_e2e.py --steps 80): position, and statistics of the mixing
EL = J('e2e/e2elong_N4096.json'); ST_ = EL['steps'][1:]; tt = [x['t'] for x in ST_]
fig = panel(W4, H); ax = fig.add_subplot()
for key, lab, st_ in (('frozen', 'Frozen flow', dict(color=FRZ)), ('operator', 'Flow-map operator', dict(color=OP, lw=1.3)), ('coarse64p', 'Solver, 64²', dict(color=SOL)), ('coarse128p', 'Solver, 128²', dict(color=SOL2, ls='--'))): ax.plot(tt, [1e4*x[key]['shift_box'] for x in ST_], label=lab, **st_)
ax.set_yscale('log'); plain_log(ax, 'y', [1, 10, 100], ['1', '10', '100']); ax.set_xlim(0, 41); ax.set_xticks([0, 10, 20, 30, 40]); ax.set_ylim(0.3, 300); grid(ax); ax.set_xlabel('Time (turnover times)'); ax.set_ylabel('Front displacement ($10^{-4}$ box lengths)'); ax.legend(loc='lower right', **LEG); ax.set_title('Free rollout, position'); savepanel(fig, 'rule_e_long')
fig = panel(W4, H); ax = fig.add_subplot(); ax.axhline(0, color=PAL['slate_lt'], lw=0.8, zorder=1)
for key, col in (('operator', OP), ('coarse64p', SOL)):
    ax.plot(tt, [100*(x[key]['tv']/x['tv'] - 1) for x in ST_], color=col, lw=1.1); ax.plot(tt, [100*(x[key]['var']/x['var'] - 1) for x in ST_], color=col, lw=0.9, ls=(0, (2.2, 1.4)))
ax.set_xlim(0, 41); ax.set_xticks([0, 10, 20, 30, 40]); ax.set_ylim(-6, 6); grid(ax); ax.set_xlabel('Time (turnover times)'); ax.set_ylabel('Difference from reference (%)')
l1 = ax.legend([Line2D([], [], color=c_, lw=1.1) for c_ in (OP, SOL)], ['Flow-map operator', 'Solver, 64²'], loc='upper left', **LEG); ax.add_artist(l1); ax.legend([Line2D([], [], color=PAL['axis'], lw=1.1), Line2D([], [], color=PAL['axis'], lw=0.9, ls=(0, (2.2, 1.4)))], ['Front length', 'Variance'], loc='lower left', **LEG); ax.set_title('Free rollout, mixing'); savepanel(fig, 'rule_f_stats')

# ---- g  displacement of the dye front in box lengths along the rollout, three grids
fig = panel(W4, H); ax = fig.add_subplot(); LS = {1024: ':', 4096: '--', 16384: '-'}
for n in (1024, 4096, 16384):
    e = J(f'e2e/e2e_N{n}.json')
    if not e: continue
    t = [s['t'] for s in e['steps'][1:]]
    for key, col in (('frozen', FRZ), ('operator', OP), ('coarse64', SOL)): ax.plot(t, [1e4*s[key]['shift_box'] for s in e['steps'][1:]], color=col, ls=LS[n], marker='o' if n == 16384 else None, ms=2.6)
ax.set_yscale('log'); plain_log(ax, 'y', [1, 10, 100], ['1', '10', '100']); ax.set_xticks([2, 4, 6, 8]); ax.set_xlim(1.6, 8.4); grid(ax); ax.set_xlabel('Time (turnover times)'); ax.set_ylabel('Front displacement ($10^{-4}$ box lengths)')
ax.set_ylim(0.07, 150)
l1 = ax.legend([Line2D([], [], color=c_, lw=1.0) for c_ in (FRZ, OP, SOL)], ['Frozen flow', 'Operator', 'Solver, 64²'], loc='lower left', **LEG); ax.add_artist(l1)
ax.legend([Line2D([], [], color=PAL['axis'], lw=0.9, ls=LS[n]) for n in LS], [f'{n:,}²' for n in LS], loc='lower right', **LEG); ax.set_title('One displacement on three grids'); savepanel(fig, 'rule_g_box')

# ---- g  equal cost on 1,024 x 1,024 points
E = J('rule/eq_N1024_alone4.json') or J('rule/eq_N1024_alone.json') or J('rule/eq_N1024.json'); fig = panel(W4, H); ax = fig.add_subplot(); pts = []
for k, r in E['map'].items():
    if k.startswith('coarse') and k.endswith('p'): pts.append((m(r['sec']), 100*m(np.array(r['err'])[:, -1]), int(k[6:-1])))
pts.sort(key=lambda p: p[2]); ax.plot([p[0] for p in pts], [p[1] for p in pts], color=SOL, marker='s', label='Solver map + pull-back', zorder=4)
for x, y, n in pts: ax.annotate(f'{n}', (x, y), textcoords='offset points', xytext=(3, 2), fontsize=5.2, color=SOL)
if 'operator' in E['map']: r = E['map']['operator']; ax.plot([m(r['sec'])], [100*m(np.array(r['err'])[:, -1])], color=OP, marker='o', ms=5, ls='none', label='Flow-map operator', zorder=5)
dp = {}
for k, r in E['direct'].items():
    n = int(k.split('_')[0]); q = (m(r['sec']), 100*m(np.array(r['err'])[:, -1]))
    if n not in dp or q[1] < dp[n][1]: dp[n] = q
ns = sorted(dp); ax.plot([dp[n][0] for n in ns], [dp[n][1] for n in ns], color=INK, marker='D', ms=3.6, ls='--', label='Direct solver', zorder=3)
for n in ns: ax.annotate(f'{n}', dp[n], textcoords='offset points', xytext=(3, 2), fontsize=5.2, color=INK)
ax.set_xscale('log'); ax.set_yscale('log'); ax.minorticks_off(); grid(ax, 'both'); plain_log(ax, 'y', [1, 10, 100], ['1', '10', '100']); ax.set_xlabel('Wall time for eight turnover times (s)'); ax.set_ylabel('Error after 16 steps (%)')
ax.legend(loc='upper right', **LEG); ax.set_title('Equal cost on 1,024 × 1,024'); savepanel(fig, 'rule_k_equal')

# ---- h  error along the rollout on 1,024 x 1,024 points, maps and direct solvers
fig = panel(W4, H); ax = fig.add_subplot(); t = 0.5*np.arange(1, 17)
for k, lab, st in (('coarse64p', 'Solver map, 64', dict(color=SOL)), ('coarse128p', 'Solver map, 128', dict(color=SOL2, ls='--')), ('operator', 'Operator', dict(color=OP, lw=1.3))):
    if k in E['map']: ax.plot(t, 100*np.mean(E['map'][k]['err'], 0), label=lab, **st)
for n, ls in ((256, ':'), (512, '-.')):
    best = min((k for k in E['direct'] if k.startswith(f'{n}_')), key=lambda k: m(np.array(E['direct'][k]['err'])[:, -1]), default=None)
    if best: ax.plot(t, 100*np.mean(E['direct'][best]['err'], 0), color=INK, ls=ls, lw=0.9, label=f'Direct, {n}')
ax.set_yscale('log'); plain_log(ax, 'y', [0.1, 1, 10], ['0.1', '1', '10']); ax.set_xticks([2, 4, 6, 8]); ax.set_xlim(0.3, 8.2); grid(ax); ax.set_xlabel('Time (turnover times)'); ax.set_ylabel('Error (%)'); ax.legend(loc='lower right', **LEG)
ax.set_title('Rollout on 1,024 × 1,024'); savepanel(fig, 'rule_l_curves')

B = Brick('fig_rule'); B.row([('a', 'rule_a_ratio'), ('b', 'rule_b_alpha'), ('c', 'rule_c_grid'), ('d', 'rule_d_blind')], gutter=3.4, gap=3.0)
B.row([('e', 'rule_e_long'), ('f', 'rule_f_stats'), ('g', 'rule_g_box'), ('h', 'f2_f_front')], gutter=3.4, gap=3.0)
B.row([('i', 'f2_e_forced'), ('j', 'f2_g_time'), ('k', 'rule_k_equal'), ('l', 'rule_l_curves')], gutter=3.4); B.render()
