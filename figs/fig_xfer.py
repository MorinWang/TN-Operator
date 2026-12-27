"""Fig. 2 of the paper: resolution transfer belongs to the map.
a  one-step error on the training grid, with the floor of the pull-back;  b  rollout;  c  one step on finer grids (panels of fig2.py);
d  flows with other spectra than the training set (b2d_rule.py);  e  error against wall time on 4,096 x 4,096 points, maps against
direct solvers on coarser grids (b2d_equalcost.py);  f  displacement of a dye front (panel of fig2.py);  g  the dye fields (panel of fig2.py).
Run fig2.py first: it exports the panels reused here."""
import numpy as np, os, glob
from style import *
from brick import Brick
for f_ in glob.glob(os.path.join(PANELS, 'xfer_*.pdf')): os.remove(f_)
RU = J('rule/rule2.json'); LEG = dict(fontsize=5.4, handlelength=1.6, labelspacing=0.16, borderaxespad=0.1); SOL, SOL2, OP, FRZ, INK = C['solver'], C['solver2'], C['learned'], C['frozen'], C['grid']
W4 = (174 - 3*3.4)/4; H = 45.0; m = lambda x: 100*float(np.mean(x))

# ---- d  one step on 1,024 x 1,024 points for initial spectra peaked at 6 (as in training), 12 and 24
fig = panel(W4, H); ax = fig.add_subplot(); kp = [6, 12, 24]; R4 = [RU[f'N1024_kp{k}']['runs']['4'] for k in kp]
for key, lab, st in (('frozen', 'Frozen flow', dict(color=FRZ, marker='D')), ('coarse64p', 'Solver, 64²', dict(color=SOL, marker='s')), ('coarse128p', 'Solver, 128²', dict(color=SOL2, marker='s', ls='--')),
                     ('operator', 'Flow-map operator', dict(color=OP, marker='o', lw=1.3, zorder=5))):
    ax.plot(kp, [m(r[key]['err']) for r in R4], label=lab, **st)
R3 = J('rule/rule3.json')
if R3 and all('4' in R3[f'N1024_kp{k}']['runs'] for k in kp): ax.plot(kp, [m(R3[f'N1024_kp{k}']['runs']['4']['extrap']['err']) for k in kp], color=FRZ, marker='D', ls='--', mfc='white', mec=FRZ, mew=0.8, label='Extrapolated flow', zorder=3)
ax.plot(kp, [m(r['floor']) for r in R4], color=INK, marker='X', ls=':', lw=0.8, ms=3.6, label='Map of the simulation')
ax.set_xscale('log', base=2); ax.set_yscale('log'); plain_log(ax, 'x', kp, ['6', '12', '24']); plain_log(ax, 'y', [0.1, 1, 10], ['0.1', '1', '10']); ax.set_xlim(5, 29); ax.set_ylim(0.004, 60); grid(ax)
ax.set_xlabel('Peak wavenumber of the flow'); ax.set_ylabel('One-step error (%)'); ax.legend(loc='lower right', ncol=2, columnspacing=0.8, **{**LEG, 'fontsize': 5.0}); ax.set_title('Spectra never trained on')
ax.annotate('training', (6, 0.11), textcoords='offset points', xytext=(0, -8), fontsize=5.2, color=PAL['muted'], ha='center'); savepanel(fig, 'xfer_d_spectra')
for k, r in zip(kp, R4): print('peak', k, {key: round(m(r[key]['err']), 2) for key in ('operator', 'coarse64p', 'coarse128p', 'frozen')}, 'floor', round(m(r['floor']), 2))

# ---- e  error after eight turnover times against wall time: coarse maps with pull-back and direct solvers on coarser grids
E = J('rule/eq_N4096_alone4.json') or J('rule/eq_N4096_alone.json') or J('rule/eq_N4096.json') or J('rule/eq_N1024.json'); fig = panel(W4, H); ax = fig.add_subplot(); pts = []
for k, r in E['map'].items():
    if k.startswith('coarse') and k.endswith('p') and int(k[6:-1]) >= 64: pts.append((float(np.mean(r['sec'])), m(np.array(r['err'])[:, -1]), int(k[6:-1])))
pts.sort(); ax.plot([p[0] for p in pts], [p[1] for p in pts], color=SOL, marker='s', label='Solver map + pull-back', zorder=4)
for x, y, n in pts: ax.annotate(f'{n}²', (x, y), textcoords='offset points', xytext={64: (5, -2), 128: (-5, -6), 256: (-2, -9), 512: (5, -8)}.get(n, (5, -2)), fontsize=5.2, color=SOL, ha={128: 'right', 256: 'center'}.get(n, 'left'))
if 'operator' in E['map']: r = E['map']['operator']; ax.plot([float(np.mean(r['sec']))], [m(np.array(r['err'])[:, -1])], color=OP, marker='o', ms=5, ls='none', label='Flow-map operator', zorder=5)
dp = {}
for k, r in E['direct'].items():
    n = int(k.split('_')[0]); q = (float(np.mean(r['sec'])), m(np.array(r['err'])[:, -1]))
    if n not in dp or q[1] < dp[n][1]: dp[n] = q
ns = sorted(dp); ax.plot([dp[n][0] for n in ns], [dp[n][1] for n in ns], color=INK, marker='D', ms=3.6, ls='--', label='Direct solver, coarser grid', zorder=3)
for n in ns: ax.annotate(f'{n:,}²', dp[n], textcoords='offset points', xytext=(3, 4) if n == 2048 else (-5, -2), fontsize=5.2, color=INK, ha='left' if n == 2048 else 'right')
ax.set_xscale('log'); ax.set_yscale('log'); ax.minorticks_off(); grid(ax, 'both'); plain_log(ax, 'x', [0.1, 1, 10], ['0.1', '1', '10']); plain_log(ax, 'y', [1, 10, 100], ['1', '10', '100']); ax.set_xlim(0.07, 40); ax.set_ylim(0.6, 300); ax.set_xlabel('Wall time for eight turnover times (s)'); ax.set_ylabel('Error after 16 steps (%)')
ax.legend(loc='upper right', **LEG); ax.set_title(f"Equal cost on {E['N']:,} × {E['N']:,}"); savepanel(fig, 'xfer_e_equal')

# ---- g  the same 16 maps move a dye on three grids: the position of the front against its pointwise error (dye_e2e.py)
fig = panel(W4, H); gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.45]); a1 = fig.add_subplot(gs[0]); a2 = fig.add_subplot(gs[1], sharex=a1); Ns = [1024, 4096, 16384]; E2 = {n: J(f'e2e/e2e_N{n}.json')['steps'][-1] for n in Ns}
for mk_, col, mk, lab in (('coarse64', SOL, 's', 'Solver, 64²'), ('operator', OP, 'o', 'Flow-map operator')):
    a1.plot(Ns, [1e4*E2[n][mk_]['shift_box'] for n in Ns], color=col, marker=mk, label=lab, zorder=4); a2.plot(Ns, [100*E2[n][mk_]['rel_l2'] for n in Ns], color=col, marker=mk, label=lab, zorder=4)
    print(mk_, 'shift box', [round(1e4*E2[n][mk_]['shift_box'], 2) for n in Ns], 'L2 %', [round(100*E2[n][mk_]['rel_l2'], 1) for n in Ns], 'cells', [round(E2[n][mk_]['shift_cells'], 2) for n in Ns])
for a_ in (a1, a2): a_.set_xscale('log', base=2); a_.set_xlim(700, 24000); grid(a_)
plain_log(a2, 'x', Ns, [f'{n:,}' for n in Ns]); a1.tick_params(labelbottom=False); a1.set_ylim(0, 9); a1.set_yticks([0, 4, 8]); a2.set_ylim(0, 26); a2.set_yticks([0, 10, 20])
a1.set_ylabel('Front shift\n($10^{-4}$ box)'); a2.set_ylabel('Difference (%)'); a2.set_xlabel('Grid points per side of the dye'); a2.legend(loc='lower right', **LEG); a1.set_title('Position and pointwise error'); savepanel(fig, 'xfer_g_dye')

B = Brick('fig_xfer'); B.row([('a', 'f2_a_onestep'), ('b', 'f2_b_rollout'), ('c', 'f2_c_resolution')], gutter=3.6, gap=3.0)
B.row([('d', 'f2_d_rollres'), ('e', 'xfer_d_spectra'), ('f', 'xfer_e_equal'), ('g', 'xfer_g_dye')], gutter=3.4, gap=3.0); B.row([('h', 'f2_h_images')]); B.render()
