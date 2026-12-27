"""Fig. 1 of the paper: the error of a flow map is a displacement.
a  coarse flow and its map,  b  the dye with zooms (panels of fig1.py);  c  sketch of the displacement and of the error it makes;
d  displacement of the maps of coarse solvers against step times unresolved velocity;  e  error added to the field against
displacement times inverse gradient length;  f  displacement of a dye front against the grid that holds the dye.
Data: results/rule/rule2.json (b2d_rule.py), results/e2e/e2e_N*.json (dye_e2e.py). Run fig1.py first: it exports panels a and b."""
import numpy as np, os, glob, math
from style import *
from brick import Brick
for f_ in glob.glob(os.path.join(PANELS, 'law_*.pdf')): os.remove(f_)
D = J('rule/rule2.json') or J('rule/rule.json'); LEG = dict(fontsize=5.4, handlelength=1.3, labelspacing=0.16, borderaxespad=0.1)
SOL, OP, FRZ, INK = C['solver'], C['learned'], C['frozen'], C['grid']
NCC = {16: '#F3C4B1', 32: '#E8946F', 64: '#D96B43', 128: '#A8401F', 256: '#5E1F0C'}; MK = {'N256_kp6': 'o', 'N1024_kp6': 's', 'N1024_kp12': '^', 'N1024_kp24': 'D'}
LAB = {'N256_kp6': 'Peak 6', 'N1024_kp6': 'Peak 6, fine', 'N1024_kp12': 'Peak 12', 'N1024_kp24': 'Peak 24'}
rows = []
for test, o in D.items():
    for st, r in o['runs'].items():
        fl, kw = float(np.mean(r['floor'])), float(np.mean(r['kw']))
        for k, v in r.items():
            if not isinstance(v, dict) or 'err' not in v: continue
            Nc = int(k[6:-1]) if k.startswith('coarse') else None; e, dl = float(np.mean(v['err'])), float(np.mean(v['delta']))
            rows.append(dict(test=test, tau=r['tau'], model=k, Nc=Nc, err=e, floor=fl, delta=dl, kw=kw, ug=float(np.mean(r['ugt'][str(Nc)])) if Nc else None, ex=math.sqrt(max(e*e - fl*fl, 0.0))))
W3 = (174 - 3*3.6)/4; H = 44.0

# ---- c  sketch: the same value read at two places
fig = panel(W3, H, layout=None); ax = axmm(fig, 0.6, 0.6, W3 - 1.2, H - 6.0); ax.set_xlim(0, 10); ax.set_ylim(0, 10); image_frame(ax)
xx = np.linspace(0, 10, 240); yy = np.linspace(0, 10, 240); X, Y = np.meshgrid(xx, yy); front = 0.5*(1 + np.tanh((Y - 4.4 - 1.0*np.sin(0.55*X + 0.4))/0.75))
ax.imshow(front, extent=(0, 10, 0, 10), origin='lower', cmap=CM_DYE, vmin=-0.02, vmax=3.2, aspect='auto', zorder=0)
ax.contour(X, Y, front, levels=[0.12, 0.3, 0.5, 0.7, 0.88], colors=[PAL['blue_lt']], linewidths=0.45, zorder=1)
P0 = np.array([8.3, 8.3]); A = np.array([3.3, 6.3]); Bp = np.array([2.7, 3.6])
for Q, col, ls, rad in ((A, INK, '-', -0.22), (Bp, SOL, (0, (3.2, 1.6)), -0.30)):
    ax.add_patch(FancyArrowPatch(P0, Q, connectionstyle=f'arc3,rad={rad}', arrowstyle='-|>', mutation_scale=6.5, lw=1.0, color=col, ls=ls, zorder=4, shrinkA=2.5, shrinkB=2.0))
ax.plot(*P0, 'o', color=INK, ms=4.4, zorder=6); ax.plot(*A, 'o', color=INK, ms=3.8, zorder=6); ax.plot(*Bp, 'o', color=SOL, ms=3.8, zorder=6)
ax.annotate('', xy=Bp + [-0.55, 0.05], xytext=A + [-0.55, -0.05], arrowprops=dict(arrowstyle='<->', lw=0.8, color=PAL['red'], shrinkA=0, shrinkB=0), zorder=7)
ax.text(1.75, 4.95, '$\\delta$', color=PAL['red'], fontsize=8, fontweight='bold', ha='center', va='center')
ax.text(8.3, 9.0, 'point read', fontsize=5.8, ha='center', va='bottom'); ax.text(5.4, 8.75, 'true map', fontsize=5.8, color=INK, ha='center', rotation=17)
ax.text(7.35, 4.15, 'coarse map', fontsize=5.8, color=SOL, ha='center', fontweight='bold')
ax.text(5.0, 0.9, 'field error = $\\delta$ $\\times$ gradient', fontsize=5.9, ha='center', va='center', color=INK, fontweight='bold')
fig.text(0.5, (H - 2.4)/H, 'Same value, wrong place', ha='center', va='center', fontsize=6.5, fontweight='bold')
savepanel(fig, 'law_c_sketch')

# ---- d  displacement of solver maps against step times unresolved velocity: every combination that was run (b2d_rule.py, tag rule4)
R4 = J('rule/rule4.json'); MK4 = {'N256_kp6': 'o', 'N1024_kp6': 's', 'N1024_kp12': '^', 'N1024_kp24': 'D', 'N1024_s53': 'v', 'N512_kolmo': 'P'}
LAB4 = {'N256_kp6': 'Peak 6', 'N1024_kp6': 'Peak 6, fine', 'N1024_kp12': 'Peak 12', 'N1024_kp24': 'Peak 24', 'N1024_s53': 'Slope −5/3', 'N512_kolmo': 'Forced'}
r4 = []
for test, o in R4.items():
    for st, r in o['runs'].items():
        fl, kw, wr, ur = (float(np.mean(r[k])) for k in ('floor', 'kw', 'wrms', 'urms'))
        for Nc in (16, 32, 64, 128, 256):
            k = f'coarse{Nc}p'
            if k not in r or Nc >= o['N']: continue
            e, dl, ug = float(np.mean(r[k]['err'])), float(np.mean(r[k]['delta'])), float(np.mean(r['ugt'][str(Nc)]))
            r4.append(dict(test=test, tau=r['tau'], tw=r['tau']*wr, Nc=Nc, err=e, floor=fl, delta=dl, kw=kw, ug=ug, frac=ug/ur, forced=r['forced'], ex=math.sqrt(max(e*e - fl*fl, 0.0))))
FR, TW = 0.01, 0.6                                # stated before looking at the outcome: the grid leaves out at least 1% of the velocity; steps of up to 0.6 turnover times
fig = panel(W3, H); ax = fig.add_subplot(); ax.plot([1e-8, 1], [1e-8, 1], color=PAL['slate_lt'], lw=0.8, zorder=1)
for q in r4:
    x, y, mk = q['tau']*q['ug'], q['delta'], MK4[q['test']]
    if q['frac'] < FR: ax.plot([x], [y], marker=mk, color=PAL['slate_xlt'], ms=2.8, ls='none', zorder=2, mec=PAL['slate_lt'], mew=0.3)
    elif q['tw'] > TW: ax.plot([x], [y], marker=mk, ms=3.4, ls='none', zorder=3, mfc='white', mec=NCC[q['Nc']], mew=0.7)
    else: ax.plot([x], [y], marker=mk, color=NCC[q['Nc']], ms=3.4, ls='none', zorder=4)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(1e-6, 0.6); ax.set_ylim(1e-6, 0.6); ax.minorticks_off(); grid(ax, 'both')
ax.set_xlabel('Step $\\times$ unresolved velocity, $\\tau u_>$'); ax.set_ylabel('Displacement of the map, $\\delta$')
h1 = [Line2D([], [], marker='o', color=NCC[n], ls='none', ms=3.4) for n in (16, 32, 64, 128, 256)]; l1 = ax.legend(h1, ['16', '32', '64', '128', '256'], title='Solver grid side', title_fontsize=5.2, loc='upper left', **{**LEG, 'fontsize': 5.2}); ax.add_artist(l1)
h2 = [Line2D([], [], marker=MK4[t], color=PAL['axis'], ls='none', ms=3.2) for t in MK4] + [Line2D([], [], marker='o', ls='none', ms=3.2, mfc='white', mec=PAL['axis'], mew=0.7), Line2D([], [], marker='o', color=PAL['slate_xlt'], ls='none', ms=2.8, mec=PAL['slate_lt'], mew=0.3)]
ax.legend(h2, [LAB4[t] for t in MK4] + ['Longer steps', 'Below 1% left out'], loc='lower right', **{**LEG, 'fontsize': 5.0, 'labelspacing': 0.1}); ax.set_title('Displacement'); savepanel(fig, 'law_d_disp')
sh = [q for q in r4 if q['frac'] >= FR and q['tw'] <= TW]; rat = np.array([q['delta']/(q['tau']*q['ug']) for q in sh]); print('all', len(r4), 'short and >=1%:', len(sh), 'ratio min %.3f max %.3f median %.3f' % (rat.min(), rat.max(), np.median(rat)))

# ---- e  error added to the field against displacement times inverse gradient length: vorticity (solver, operator) and the dye on three grids
sol = [q for q in r4 if not q['forced'] and q['ex'] > 2*q['floor']]            # the map error can be told from the error of the pull-back; the forced flow is left out (its vorticity is not only moved)
fig = panel(W3, H); ax = fig.add_subplot()
a0 = float(np.median([q['ex']/(q['delta']*q['kw']) for q in sol if q['ex'] < 0.10])); xs = np.array([1e-5, 30]); ax.plot(xs, a0*xs, color=PAL['axis'], lw=0.9, zorder=5)
for q in sol: ax.plot([q['delta']*q['kw']], [q['ex']], marker='o', color=NCC[64], ms=3.0, ls='none', zorder=3, alpha=0.75, mew=0)
for q in rows:
    if q['model'] == 'operator': ax.plot([q['delta']*q['kw']], [q['ex']], marker='o', color=OP, ms=4.4, ls='none', zorder=6, mec='white', mew=0.5)
dy = []
for n in (1024, 4096, 16384):
    o = J(f'e2e/one_N{n}.json')
    for rr in (o['res'] if o else []):
        for k, v in rr['models'].items():
            if k.startswith('coarse'): dy.append(dict(N=n, Nc=int(k[6:-1]), x=v['delta']*rr['kc'], y=v['err'], kc=rr['kc']))
for q in dy: ax.plot([q['x']], [q['y']], marker='s', color=PAL['blue'], ms=3.0, ls='none', zorder=4, mec='white', mew=0.3)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(2e-3, 20); ax.set_ylim(a0*2e-3, 3); ax.minorticks_off(); grid(ax, 'both')
ax.set_xlabel('Displacement $\\times$ gradient, $\\delta k_c$'); ax.set_ylabel('Error added to the field')
h = [Line2D([], [], marker='o', color=NCC[64], ls='none', ms=3.2), Line2D([], [], marker='s', color=PAL['blue'], ls='none', ms=3.2), Line2D([], [], marker='o', color=OP, ls='none', ms=4.2), Line2D([], [], color=PAL['axis'], lw=0.9)]
ax.legend(h, ['Vorticity, solver maps', 'Dye, solver maps', 'Vorticity, operator', f'{a0:.2f} $\\delta k_c$'], loc='lower right', **LEG); ax.set_title('Error of the field'); savepanel(fig, 'law_e_err')
al = np.array([q['ex']/(q['delta']*q['kw']) for q in sol if q['ex'] < 0.10]); print('alpha vorticity: n %d median %.3f range %.2f %.2f' % (len(al), a0, al.min(), al.max()))
ad = np.array([q['y']/q['x'] for q in dy if q['y'] < 0.10]); print('alpha dye (<10%%): n %d median %.3f range %.2f %.2f; kc %.0f to %.0f' % (len(ad), np.median(ad), ad.min(), ad.max(), min(q['kc'] for q in dy), max(q['kc'] for q in dy)))

# ---- f  displacement of the composed map after n steps over the running sum of the rule (b2d_rollmap.py, tag rollmap2): the flow given at every step,
#         and a free rollout. Coloured: the grid leaves out at least 1% of the velocity at every step. Grey: the 64 x 64 solver on the flow at the training viscosity.
RM = J('rule/rollmap2.json'); fig = panel(W3, H); ax = fig.add_subplot(); ax.axhline(1, color=PAL['slate_lt'], lw=0.8, zorder=1); nn = np.arange(1, 17); tfs, frs = [], []
for test, o in RM.items():
    ur = np.mean(np.array(o['urms_frames']), 0)
    for Nc in (32, 64, 128, 256):
        k = f'coarse{Nc}p'
        if k not in o['runs']: continue
        ug = np.mean(np.array(o['ug_frames'][str(Nc)]), 0); fr_ = 0.5*(ug[:-1] + ug[1:])/(0.5*(ur[:-1] + ur[1:])); s1 = np.mean(np.array(o['sum1'][str(Nc)]), 0)
        tf = np.mean(np.array(o['runs'][k]['delta_tf']), 0)/s1; fr = np.mean(np.array(o['runs'][k]['delta']), 0)/s1
        if fr_.min() >= FR: tfs.append(tf); frs.append(fr); ax.plot(nn, fr, color=NCC[Nc], lw=0.7, ls=(0, (2.2, 1.4)), zorder=3); ax.plot(nn, tf, color=NCC[Nc], lw=1.0, zorder=4)
        elif test == 'N256_kp6' and Nc == 64: ax.plot(nn, fr, color=PAL['slate_lt'], lw=0.8, ls=(0, (2.2, 1.4)), zorder=2); ax.plot(nn, tf, color=PAL['slate_lt'], lw=1.0, zorder=2); ax.text(12.6, 5.6, 'grid omits\nbelow 1%', fontsize=5.2, color=PAL['muted'], ha='right', va='center', linespacing=0.95)
tfs, frs = np.array(tfs), np.array(frs); ax.set_yscale('log'); plain_log(ax, 'y', [0.5, 1, 2, 4, 8], ['0.5', '1', '2', '4', '8']); ax.set_ylim(0.45, 11); ax.set_xlim(0.5, 16.5); ax.set_xticks([1, 4, 8, 12, 16]); grid(ax)
ax.set_xlabel('Number of steps'); ax.set_ylabel('Displacement / sum of $\\tau u_>$')
h = [Line2D([], [], color=PAL['axis'], lw=1.0), Line2D([], [], color=PAL['axis'], lw=0.7, ls=(0, (2.2, 1.4)))]; ax.legend(h, ['Flow given at each step', 'Free rollout'], loc='upper left', **LEG); ax.set_title('Sixteen steps'); savepanel(fig, 'law_f_roll')
print('rollout pairs', len(tfs), 'flow given: min %.2f max %.2f first step %.2f-%.2f | free, n<=8: min %.2f max %.2f | free, n=16: min %.2f max %.2f' % (tfs.min(), tfs.max(), tfs[:, 0].min(), tfs[:, 0].max(), frs[:, :8].min(), frs[:, :8].max(), frs[:, 15].min(), frs[:, 15].max()))

B = Brick('fig_law'); B.row([('a', 'f1_a_flow'), ('b', 'f1_b_field')], gutter=3.6, gap=3.2)
B.row([('c', 'law_c_sketch'), ('d', 'law_d_disp'), ('e', 'law_e_err'), ('f', 'law_f_roll')], gutter=3.6); B.render()
