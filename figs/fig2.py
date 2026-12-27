"""Fig. 2. The flow-map operator against grid operators and coarse solvers (five seeds, eight test flows; results/b2d tables).
Panels are exported one by one to figs/panels/ and assembled into a flush 180 mm brick (see brick.py)."""
from style import *
from brick import Brick
from matplotlib.patches import Patch
A = np.load(os.path.join(R, 'fig_assets.npz')); T = J('b2d/table_decay.json'); K = J('b2d/table_kolmo.json'); DY = J('b2d/table_dye.json'); INK = PAL['ink']
NS = [n for n in (256, 512, 1024, 2048, 4096) if f'N{n}_test' in T]; NL = [f'{n:,}' for n in NS]; HOL = lambda col: dict(mfc='white', mec=col, mew=0.8)
# one colour per method; solvers share coral and differ by marker and line (open square: padding rule)
M = dict(persist=('No change', C['still'], 'o', '-'), fnoS=('Grid operator, FNO', C['fno'], '^', '-'), fnoL=('Grid operator, large FNO', C['fno'], 'v', ':'), unet=('Grid operator, U-Net', C['fno'], 'P', '--'), lag0=('Frozen flow', C['frozen'], 'D', '-'), coarse32=('Solver, 32²', C['solver'], 'v', ':'),
         coarse64=('Solver, 64²', C['solver'], 's', '-'), coarse64p=('Solver, 64², padded', C['solver'], 's', ':'), coarse64e=('Solver, 64², damped', C['solver'], 'D', '-.'), coarse128=('Solver, 128²', C['solver2'], 's', '--'), lag_Nc64_K4=('Flow-map operator, 64²', C['learned'], 'o', '-'))
row = lambda n, k: T[f'N{n}_test']['rows'].get(k, {})
def series(k, metric):
    p = [(n, 100*row(n, k)[metric]['mean'], 100*row(n, k)[metric]['sd']) for n in NS if metric in row(n, k)]; return np.array(p) if p else None
def kw(k): return dict(color=M[k][1], marker=M[k][2], ls=M[k][3], lw=1.3 if k == 'lag_Nc64_K4' else 1.0, zorder=4 if k == 'lag_Nc64_K4' else 3, **(HOL(M[k][1]) if k == 'coarse64p' else {}), **(dict(ms=2.8) if k == 'coarse64e' else {}))
H = 45.0; W3 = [52.0, 58.0, 174 - 2*3.6 - 110.0]

# ---------------- a  one-step error at the training resolution (dot plot on a logarithmic axis)
fig = panel(W3[0], H); ax = fig.add_subplot(); order = [k for k in ('persist', 'fnoS', 'fnoL_lr3e-4', 'lag0', 'unet', 'coarse64', 'lag_Nc64_K4') if 'one' in row(256, k)]; v = [100*row(256, k)['one']['mean'] for k in order]; e = [100*row(256, k)['one']['sd'] for k in order]
RU = J('rule/rule2.json'); FLOOR = 100*float(np.mean(RU['N256_kp6']['runs']['4']['floor'])) if RU else None
if FLOOR: order.append('floor'); v.append(FLOOR); e.append(0.0); M['floor'] = ('Map of the simulation', INK, 'X', '-')
YL = dict(floor='Map of the\nsimulation', persist='No change', fnoS='Grid operator,\nFNO', fnoL='Grid operator,\nlarge FNO', lag0='Frozen flow', unet='Grid operator,\nU-Net', coarse64='Solver, 64²', lag_Nc64_K4='Flow-map\noperator, 64²')
M['fnoL_lr3e-4'] = M['fnoL']; YL['fnoL_lr3e-4'] = YL['fnoL']
for i, k in enumerate(order): ax.plot([0.3, v[i]], [i, i], color=PAL['slate_xlt'], lw=0.7, zorder=1); ax.errorbar([v[i]], [i], xerr=[e[i]], fmt=M[k][2], color=M[k][1], ms=5.0, elinewidth=0.6, capsize=1.6, ecolor=INK, zorder=3)
ax.set_yticks(range(len(order))); ax.set_yticklabels([YL[k] for k in order], fontsize=5.6); ax.set_ylim(len(order) - 0.4, -0.6); ax.set_xscale('log'); ax.set_xlim(0.3, 130); plain_log(ax, 'x', [1, 10, 100], ['1', '10', '100'])
for i, x in enumerate(v): ax.text(x*1.32, i, f'{x:.2f}' if x < 10 else f'{x:.0f}', va='center', fontsize=5.6, fontweight='bold' if order[i] == 'lag_Nc64_K4' else 'normal', color=INK)
ax.set_xlabel('One-step error (%)'); ax.set_title('One step at 256 × 256'); grid(ax, 'x'); ax.tick_params(axis='y', length=0)
savepanel(fig, 'f2_a_onestep')

# ---------------- b  error along a rollout of eight turnover times (band: spread over the five seeds of the operator)
fig = panel(W3[1], H); ax = fig.add_subplot(); t = 0.5*np.arange(1, 17)
for k in ('lag0', 'fnoS', 'fnoL_lr3e-4', 'unet', 'coarse64', 'coarse128', 'lag_Nc64_K4'):
    r = row(256, k)
    if 'roll_curve' not in r: continue
    y = 100*np.array(r['roll_curve']); sd = 100*np.array(r['roll_curve_sd']); lab, col, mk, ls = M[k]
    if sd.max() > 0: ax.fill_between(t, y - sd, y + sd, color=col, alpha=0.22, lw=0)
    ax.semilogy(t, y, color=col, ls=ls, lw=1.3 if k == 'lag_Nc64_K4' else 1.0, label=lab)
ax.legend(loc='lower right', handlelength=1.7, ncol=2, columnspacing=0.9, fontsize=5.2, labelspacing=0.14); ax.set_xlim(0.3, 8.2); ax.set_xticks([2, 4, 6, 8]); ax.set_ylim(0.004, 200); plain_log(ax, 'y', [0.1, 1, 10, 100], ['0.1', '1', '10', '100']); ax.set_xlabel('Time (turnover times)'); ax.set_ylabel('Error (%)'); ax.set_title('Rollout at 256 × 256'); grid(ax)
savepanel(fig, 'f2_b_rollout')

# ---------------- c, d  the same models on finer grids and lower viscosity, never seen in training
KS = ('lag0', 'fnoS', 'fnoL_lr3e-4', 'unet', 'coarse64', 'coarse64p', 'coarse64e', 'coarse128', 'lag_Nc64_K4')
def across(ax, metric, title, ylab, ylim):
    for k in KS:
        s = series(k, metric)
        if s is not None: ax.errorbar(s[:, 0], s[:, 1], yerr=s[:, 2], label=M[k][0], elinewidth=0.5, capsize=1.2, **kw(k))
    ax.set_xscale('log', base=2); ax.set_yscale('log'); plain_log(ax, 'x', NS, NL); ax.set_xlim(NS[0]/1.25, NS[-1]*1.25); ax.set_ylim(*ylim); ax.set_xlabel('Grid points per side'); ax.set_ylabel(ylab); ax.set_title(title); grid(ax)
fig = panel(W3[2], H); ax = fig.add_subplot(); across(ax, 'one', 'One step on finer grids', 'One-step error (%)', (0.0015, 90)); plain_log(ax, 'y', [0.1, 1, 10], ['0.1', '1', '10'])
ax.legend([Line2D([], [], **{k_: v_ for k_, v_ in kw(k).items() if k_ != 'zorder'}) for k in KS], [M[k][0] for k in KS], loc='lower left', ncol=2, handlelength=1.8, columnspacing=0.9)
savepanel(fig, 'f2_c_resolution')
W4 = (174 - 3*3.4)/4; H2 = 45.0
fig = panel(W4, H2); ax = fig.add_subplot(); across(ax, 'roll16', 'Eight turnovers on finer grids', 'Error after 16 steps (%)', (0.8, 600)); plain_log(ax, 'y', [1, 10, 100], ['1', '10', '100'])
savepanel(fig, 'f2_d_rollres')

# ---------------- e  forced turbulence: error along a rollout, learned map against solvers on the same and on a finer grid
fig = panel(W4, H2); ax = fig.add_subplot(); r = K['N256_test']['rows']; op = next(k for k in ('kol_Nc64_n160', 'kol_Nc64_n80') if k in r); hy = next((k for k in ('kolhybe_Nc64_n160', 'kolhybe_Nc64_n80') if k in r), None); tt_ = np.arange(1, len(r[op]['roll_curve']) + 1)
sol = 'coarse64pf' if 'coarse64pf' in r else 'coarse64'; s128 = 'coarse128pf' if 'coarse128pf' in r else 'coarse128'
for k, lab, st in (('lag0', 'Frozen flow', dict(color=C['frozen'], lw=1.0)), (sol, 'Solver, 64², padded', dict(color=C['solver'], lw=1.0, ls=':')), ('coarse64ef', 'Solver, 64², damped', dict(color=C['solver'], lw=1.0, ls='-.')), (s128, 'Solver, 128², padded', dict(color=C['solver2'], lw=1.0, ls='--')), (op, 'Flow-map operator, 64²', dict(color=C['learned'], lw=1.3)), (hy, 'Damped solver with\nlearned correction', dict(color=C['learned'], lw=1.3, ls=(0, (3, 1.5))))):
    if k and k in r: ax.semilogy(tt_, 100*np.array(r[k]['roll_curve']), label=lab, **st)
ax.set_xlim(0, 51); ax.set_xticks([1, 10, 20, 30, 40, 50]); ax.set_ylim(0.5, 30000); plain_log(ax, 'y', [1, 10, 100], ['1', '10', '100']); ax.set_xlabel('Steps'); ax.set_ylabel('Error (%)'); ax.set_title('Forced turbulence'); grid(ax); ax.legend(loc='upper left', handlelength=1.7, borderaxespad=0.1, labelspacing=0.15)
savepanel(fig, 'f2_e_forced')

# ---------------- f  displacement of a dye front at 4,096 x 4,096 (eight flows, three shapes)
fig = panel(W4, H2); ax = fig.add_subplot()
for k, lab in (('lag0', 'Frozen flow'), ('coarse32', 'Solver, 32²'), ('coarse64', 'Solver, 64²'), ('coarse128', 'Solver, 128²'), ('lag_Nc64_K4', 'Flow-map operator')):
    if k not in DY: continue
    q = DY[k]; tq = 0.5*np.array(q['rec_steps']); y = np.array(q['shift_mean']); sd = np.array(q['shift_sd']); st = kw(k); st['ms'] = 2.8
    ax.fill_between(tq, np.maximum(y - sd, 1e-2), y + sd, color=st['color'], alpha=0.2, lw=0); ax.semilogy(tq, y, label=lab, **st)
ax.set_xlabel('Time (turnover times)'); ax.set_ylabel('Front displacement (cells)'); ax.set_ylim(0.08, 2500); ax.set_xlim(0.6, 8.4); ax.set_xticks([2, 4, 6, 8]); plain_log(ax, 'y', [0.1, 1, 10, 100], ['0.1', '1', '10', '100']); ax.set_title('Dye front at 4,096 × 4,096'); grid(ax)
ax.legend(loc='upper left', ncol=2, handlelength=1.6, columnspacing=0.7, borderaxespad=0.1, labelspacing=0.15)
savepanel(fig, 'f2_f_front')

# ---------------- g  time of one step at 256 x 256 on an otherwise idle RTX 4090 (timing_quiet.json: 5 warm-up steps, 20 timed, median of 5 repeats),
#                   one field at a time (solid) and per field in a batch of eight (light)
fig = panel(W4, H2); ax = fig.add_subplot(); TS = {r_['model']: r_ for f_ in ('b2d/timing_graph_big.json', 'b2d/timing_graph.json') for r_ in J(f_)['rows'] if r_['test'] == 'N256_test'}
bars = [('frozen flow', 'Frozen flow', C['frozen']), ('fnoS_s0', 'Grid operator,\nFNO', C['fno']), ('operator lag_Nc64_K4_s0', 'Flow-map\noperator, 64²', C['learned']), ('solver 64, K=2 sub0=1', 'Solver, 64²\n12 steps', C['solver']),
        ('solver 64, default K=8 sub0=2', 'Solver, 64²\n32 steps', C['solver']), ('hybeBig_Nc64_s0', 'Corrected\nsolver, 64²', C['learned2'])]
bars = [b for b in bars if b[0] in TS and 'graph_ms_batch1' in TS[b[0]]]
v1 = [TS[k]['graph_ms_batch1'] for k, _, _ in bars]; v8 = [TS[k]['graph_ms_per_field_batch8'] for k, _, _ in bars]; ve = [TS[k]['ms_batch1'] for k, _, _ in bars]; y = np.arange(len(bars)); hb = 0.36
ax.barh(y - hb/2, v1, color=[c for _, _, c in bars], height=hb, edgecolor='white', linewidth=0.4, zorder=3)
ax.barh(y + hb/2, v8, color=[c for _, _, c in bars], alpha=0.38, height=hb, edgecolor='white', linewidth=0.4, zorder=3)
for i_, (x1, x8, xe) in enumerate(zip(v1, v8, ve)):
    ax.text(x1*1.3, i_ - hb/2, f'{x1:.1f}' if x1 >= 1 else f'{x1:.2f}', va='center', fontsize=5.5, fontweight='bold' if 'lag' in bars[i_][0] else 'normal', color=INK); ax.text(x8*1.3, i_ + hb/2, f'{x8:.2f}' if x8 < 1 else f'{x8:.1f}', va='center', fontsize=5.3, color=PAL['muted'])
ax.set_yticks(y); ax.set_yticklabels([b[1] for b in bars]); ax.invert_yaxis(); ax.set_xscale('log'); ax.set_xlim(0.05, 60); plain_log(ax, 'x', [0.1, 1, 10], ['0.1', '1', '10']); ax.set_xlabel('Time per step and field (ms)'); ax.set_title('Cost of one step, 256 × 256'); grid(ax, 'x')
ax.legend(handles=[Patch(color=PAL['slate'], label='one field'), Patch(color=PAL['slate'], alpha=0.38, label='batch of 8')], loc='upper right', fontsize=5.3, handlelength=1.0, borderaxespad=0.2, labelspacing=0.15)
savepanel(fig, 'f2_g_time')

# ---------------- h  the whole dye field after eight turnover times at 4,096 x 4,096 and where it differs from the reference
g5 = 2.2; S = (174.0 - 4*g5)/5; fig = panel(174.0, S + 4.2, layout=None); ref = A['dns_dense_N4096_s16_lo'].astype(float)
tiles = [('Reference', ref, CM_DYE), ('Flow-map operator', A['lag_dense_N4096_s16_lo'].astype(float), CM_DYE), ('Difference', None, CM_ERR), ('Frozen flow', A['lag0_dense_N4096_s16_lo'].astype(float), CM_DYE), ('Difference', None, CM_ERR)]
for i, (ttl, im, cm) in enumerate(tiles):
    ax = axmm(fig, i*(S + g5), 0, S, S, frame=True); ax.set_title(ttl, pad=2.6)
    if im is None: im = np.abs(tiles[i-1][1] - ref); note(ax, 0.04, 0.045, 'front displaced by %.1f cells' % DY['lag_Nc64_K4' if i == 2 else 'lag0']['shift_mean'][-1] if (i == 4) is False else 'front displaced by %.0f cells' % DY['lag0']['shift_mean'][-1], tone='slate', va='bottom')
    ax.imshow(im.T, origin='lower', cmap=cm, vmin=0, vmax=1, interpolation='bilinear')
    if i == 0: ax.plot([0.06*ref.shape[0], 0.06*ref.shape[0] + ref.shape[0]/4], [0.06*ref.shape[0]]*2, color=INK, lw=1.2, solid_capstyle='butt'); ax.text(0.06*ref.shape[0] + ref.shape[0]/8, 0.085*ref.shape[0], '1,024 cells', ha='center', va='bottom', fontsize=5.5)
cbar(fig, S - 11.5, 6.2, 9.0, 1.1, CM_DYE, 0, 1, label='Dye'); cbar(fig, 3*S + 2*g5 - 11.5, S - 3.2, 9.0, 1.1, CM_ERR, 0, 1, label='Difference')
savepanel(fig, 'f2_h_images')

B = Brick('fig2'); B.row([('a', 'f2_a_onestep'), ('b', 'f2_b_rollout'), ('c', 'f2_c_resolution')], gutter=3.6, gap=3.0)
B.row([('d', 'f2_d_rollres'), ('e', 'f2_e_forced'), ('f', 'f2_f_front'), ('g', 'f2_g_time')], gutter=3.4, gap=3.0); B.row([('h', 'f2_h_images')]); B.render()
