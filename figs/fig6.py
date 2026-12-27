"""Fig. 6. Where the approach stops working: fields without fronts, generic gates, better solvers, and reactions that are sensitive to mixing.
Panels are exported one by one to figs/panels/ and assembled into a flush 180 mm brick (see brick.py)."""
import re, glob
from style import *
from brick import Brick
OB = J('objects.json'); o = OB['0.03']; o1 = OB['0.01']; T = J('b2d/table_decay.json'); A = np.load(os.path.join(R, 'fig_assets.npz')); INK = PAL['ink']; HOL = lambda col: dict(mfc='white', mec=col, mew=0.8)
H = 45.0; S = H - 4.3; Wa = 2*S + 2.4; Wb = (174 - Wa - 2*3.6)/2

# ---------------- a  the two kinds of field: turbulent vorticity fills the domain at every scale, a dye is flat away from its fronts
fig = panel(Wa, H, layout=None); w = A['w256'].astype(float); v = np.abs(w).max()
ax = axmm(fig, 0, 0, S, S, frame=True); ax.imshow(w.T, origin='lower', cmap=CM_VORT, vmin=-v, vmax=v, interpolation='bilinear'); ax.set_title('Turbulent vorticity', pad=2.6); q = o['vorticity_N1024']['32']
note(ax, 0.04, 0.045, f"Fourier {q['fourier']:,}\ntensor train {q['qtt']:,}", tone='coral', va='bottom')
ax = axmm(fig, S + 2.4, 0, S, S, frame=True); ax.imshow(A['lag_dense_N4096_s16_lo'].astype(float).T, origin='lower', cmap=CM_DYE, vmin=0, vmax=1, interpolation='bilinear'); ax.set_title('Stirred dye', pad=2.6); q = o['dye_N4096']['16']
note(ax, 0.04, 0.045, f"Fourier {q['fourier']:,}\ntensor train {q['qtt']:,}", tone='teal', va='bottom')
savepanel(fig, 'f5_a_fields')

# ---------------- b  three objects, two representations (numbers stored at 3% error)
fig = panel(Wb, H); ax = fig.add_subplot(); items = [('Flow map,\nhalf a step', o['map_step_N1024']['31']), ('Flow map,\neight turnovers', o['map_cumulative_N1024']['31']), ('Vorticity,\n1,024²', o['vorticity_N1024']['32']), ('Dye,\n4,096²', o['dye_N4096']['16'])]
for i, (lab, q) in enumerate(items):
    ax.plot([q['fourier'], q['qtt']], [i, i], color=PAL['slate_lt'], lw=1.0, zorder=2); ax.plot([q['fourier']], [i], 'o', color=C['fourier'], ms=5, zorder=3, label='Fourier' if i == 0 else None); ax.plot([q['qtt']], [i], 's', color=C['tt'], ms=5, zorder=3, label='Tensor train' if i == 0 else None)
    r_ = q['qtt']/q['fourier']; ax.text(max(np.sqrt(q['qtt']*q['fourier']), 1.1e4), i - 0.2, f'{r_:.1f} times more' if r_ >= 1 else f'{1/r_:.1f} times fewer', fontsize=5.6, fontweight='bold', va='bottom', ha='center', color=PAL['red'] if r_ > 1 else C['tt'])
ax.set_xscale('log'); ax.set_yticks(range(len(items))); ax.set_yticklabels([i_[0] for i_ in items], fontsize=5.6); ax.set_ylim(len(items) - 0.4, -1.35); ax.set_xlabel('Numbers stored, 3% error'); ax.set_xlim(1.5e3, 2e6); ax.minorticks_off(); grid(ax, 'x'); ax.tick_params(axis='y', length=0)
ax.legend(loc='upper right', ncol=2, columnspacing=0.8, borderaxespad=0.0, handletextpad=0.2); ax.set_title('Each object has its own best form')
savepanel(fig, 'f5_b_objects')

# ---------------- c  vorticity against resolution at two tolerances
fig = panel(Wb, H); ax = fig.add_subplot(); Ns = [N for N in (256, 512, 1024, 2048) if f'vorticity_N{N}' in o or f'vorticity_N{N}' in o1]
ax.loglog(Ns, [N*N for N in Ns], color=C['grid'], label='Grid')
for tab, ls, lab, hol in ((o, '-', '3% error', False), (o1, '--', '1% error', True)):
    n_ = [N for N in Ns if f'vorticity_N{N}' in tab]; key = lambda N: list(tab[f'vorticity_N{N}'].values())[-1]
    ax.loglog(n_, [key(N)['qtt'] for N in n_], 's', ls=ls, color=C['tt'], label=f'Tensor train, {lab}', **(HOL(C['tt']) if hol else {})); ax.loglog(n_, [key(N)['fourier'] for N in n_], 'o', ls=ls, color=C['fourier'], label=f'Fourier, {lab}', **(HOL(C['fourier']) if hol else {}))
ax.set_xscale('log', base=2); plain_log(ax, 'x', Ns, [f'{n:,}' for n in Ns]); ax.set_xlim(Ns[0]/1.2, Ns[-1]*1.2); ax.set_ylim(2e3, 3e9); ax.set_yticks([1e4, 1e5, 1e6, 1e7]); ax.minorticks_off(); plain_log(ax, 'x', Ns, [f'{n:,}' for n in Ns]); ax.set_xlabel('Grid points per side'); ax.set_ylabel('Numbers stored'); grid(ax)
ax.legend(loc='upper left', ncol=1, handlelength=1.8, labelspacing=0.15, borderaxespad=0.0); ax.set_title('Vorticity favours Fourier')
savepanel(fig, 'f5_c_vorticity')

# ---------------- d  generic local gates on the state (256 x 256 vorticity, bond dimension 16)
W3 = (174 - 2*3.6)/3; fig = panel(W3, H); ax = fig.add_subplot(); L3 = open(os.path.join(R, '..', 'checks', 'logs', 'c3_disentangler_central.out')).read().split('N=1024')[0]; r3 = re.search(r'chi= 16 .*?identity ([\d.]+) .*?\| orth ([\d.]+) .*?ctrl-3 ([\d.]+)', L3)
L4 = open(os.path.join(R, '..', 'checks', 'logs', 'c4_disentangler_fair.out')).read(); r4 = re.search(r'chi= 16\s+identity err ([\d.]+) params\s+\d+ \| ctrl-3 err ([\d.]+)', L4)
cut = [100*float(r3.group(i)) for i in (1, 2, 3)]; tot = [100*float(r4.group(1)), np.nan, 100*float(r4.group(2))]
ax.bar(np.arange(3) - 0.2, cut, 0.38, color=PAL['slate_xlt'], edgecolor='white', linewidth=0.4, label='The bond the gates act on', zorder=3); ax.bar(np.arange(3) + 0.2, tot, 0.38, color=C['tt'], edgecolor='white', linewidth=0.4, label='Whole field', zorder=3)
for xx, v_ in list(zip(np.arange(3) - 0.2, cut)) + [(xx, v_) for xx, v_ in zip(np.arange(3) + 0.2, tot) if not np.isnan(v_)]: ax.text(xx, v_ + 0.5, f'{v_:.1f}', ha='center', va='bottom', fontsize=5.6, color=INK)
ax.text(1.2, 0.8, 'not\nmeasured', ha='center', va='bottom', fontsize=5.5, color=PAL['muted']); ax.set_xticks(np.arange(3)); ax.set_xticklabels(['No gates', 'One shared gate', 'One gate\nper block']); ax.set_ylabel('Truncation error (%)'); ax.set_ylim(0, 27); grid(ax); ax.tick_params(axis='x', length=0)
ax.legend(loc='upper center', ncol=2, columnspacing=1.0); ax.set_title('Gates lower one bond, not the field')
savepanel(fig, 'f5_d_gates')

# ---------------- e  accuracy against cost of one step at 1,024 x 1,024, one field at a time on an otherwise idle RTX 4090 (timing_quiet.json)
fig = panel(W3, H); ax = fig.add_subplot(); TQ = {r_['model']: r_ for f_ in ('b2d/timing_graph.json', 'b2d/timing_graph_big.json') for r_ in J(f_)['rows'] if r_['test'] == 'N1024_test'}      # CUDA-graph replay, one field
pt = lambda k: (TQ[k]['graph_ms_batch1'], 100*TQ[k]['one_step_err'])
sv = [pt(f'solver {n}, default K=8 sub0=2') for n in (32, 64, 128)]; ax.plot(*zip(*sv), color=C['solver'], lw=0.8, ls='--', zorder=2)
P_ = [('operator lag_Nc64_K4_s0', 'Flow-map operator', C['learned'], 'o', (1.25, 0.7), 'center', {}), ('frozen flow', 'Frozen flow', C['frozen'], 'D', (1.15, 1.0), 'left', {}), ('fnoS_s0', 'Grid operator, FNO', C['fno'], '^', (0.85, 1.0), 'right', {}),
      ('unet_s0', 'U-Net', C['fno'], 'P', (0.85, 1.0), 'right', {}),
      ('solver 32, default K=8 sub0=2', 'Solver, 32²', C['solver'], 's', (1.12, 1.0), 'left', {}), ('solver 64, default K=8 sub0=2', '64²', C['solver'], 's', (1.12, 1.0), 'left', {}), ('solver 128, default K=8 sub0=2', '128²', C['solver2'], 's', (0.86, 1.0), 'right', {}),
      ('solver 64, K=2 sub0=1', '64², 12 steps', C['solver'], 's', (1.0, 0.72), 'center', HOL(C['solver'])), ('solver 64 padded, default', '64², padded', C['solver'], 'D', (1.12, 0.93), 'left', HOL(C['solver'])), ('hybeBig_Nc64_s0', 'Corrected, 64²', C['learned2'], 'P', (1.15, 1.3), 'left', {})]
for k, lab, col, mk, (fx, fy), ha, extra in P_:
    if k in TQ: xq, yq = pt(k); ax.plot([xq], [yq], mk, color=col, ms=5.0 if k.startswith('operator') else 3.8, zorder=4, **extra); ax.text(xq*fx, yq*fy, lab, ha=ha, va='center', fontsize=5.6, color=col, fontweight='bold' if k.startswith('operator') else 'normal')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(0.5, 100); ax.set_ylim(0.3, 80); plain_log(ax, 'x', [1, 3, 10, 30], ['1', '3', '10', '30']); plain_log(ax, 'y', [0.5, 1, 2, 5, 10, 20, 50], ['0.5', '1', '2', '5', '10', '20', '50']); ax.set_xlabel('Time per step (ms)'); ax.set_ylabel('One-step error (%)'); grid(ax, 'both'); ax.set_title('Accuracy against cost, 1,024²')
ax.annotate('better', xy=(0.04, 0.04), xytext=(0.26, 0.05), xycoords='axes fraction', fontsize=5.6, color=PAL['slate'], ha='left', va='bottom', arrowprops=dict(arrowstyle='-|>', color=PAL['slate'], lw=0.8, mutation_scale=6))
savepanel(fig, 'f5_e_pareto')

# ---------------- f  ratios of errors after 16 steps: learned map against solvers on the same grid, and a solver with and without a learned correction
fig = panel(W3, H); ax = fig.add_subplot(); NS = [n for n in (256, 512, 1024, 2048, 4096) if f'N{n}_test' in T]; CL = (J('b2d/closure.json') or {}).get('decay', {})
for ref, col, nm, mk, ls, extra in (('coarse64', C['learned'], 'Operator / solver, 64²', 's', '-', {}), ('coarse64p', C['learned'], 'Operator / padded solver, 64²', 's', ':', HOL(C['learned'])), ('coarse64e', C['learned'], 'Operator / damped solver, 64²', 'D', '-.', HOL(C['learned']))):
    y = [T[f'N{n}_test']['rows']['lag_Nc64_K4']['roll16']['mean']/T[f'N{n}_test']['rows'][ref]['roll16']['mean'] for n in NS]; ax.plot(NS, y, color=col, ls=ls, marker=mk, label=nm, **extra)
for key, nm, ls, extra in (('lag_Nc32_K4|coarse32', 'Operator / solver, 32²', '-', {}), ('hybe512_Nc64|coarse64e', 'Corrected, 512² data / damped solver', '--', HOL(C['learned']))):
    p_ = [(n, CL[f'N{n}_test']['pairs'][key]['roll16']['ratio']) for n in NS if key in CL.get(f'N{n}_test', {}).get('pairs', {}) and 'roll16' in CL[f'N{n}_test']['pairs'][key]]
    if p_: ax.plot(*zip(*p_), color=C['learned'], ls=ls, marker='v' if ls == '-' else 'o', label=nm, **extra)
for grp, nm, col, mk, ls in (('mixReBig_Nc64', 'Operator, 720 flows / damped solver', PAL['blue_dk'], 'o', '-'), ('hybeBig_Nc64', 'Corrected, 720 flows / damped solver', PAL['blue_dk'], 'P', '--')):
    p_ = [(n, T[f'N{n}_test']['rows'][grp]['roll16']['mean']/T[f'N{n}_test']['rows']['coarse64e']['roll16']['mean']) for n in NS if grp in T[f'N{n}_test']['rows']]
    if p_: ax.plot(*zip(*p_), color=col, ls=ls, marker=mk, ms=3.4, lw=1.2, label=nm, zorder=5)
p_ = [(n, T[f'N{n}_test']['rows']['hybeBig_Nc128']['roll16']['mean']/T[f'N{n}_test']['rows']['coarse128e']['roll16']['mean']) for n in NS if 'hybeBig_Nc128' in T[f'N{n}_test']['rows']]
if p_: ax.plot(*zip(*p_), color=PAL['blue_dk'], ls=':', marker='X', ms=3.4, lw=1.2, label='Corrected 128², 720 flows / damped 128²', zorder=5)
ax.axhline(1, color=PAL['slate'], lw=0.7); ax.text(NS[0]/1.17, 0.96, 'equal', fontsize=5.6, ha='left', va='top', color=PAL['slate']); ax.set_xscale('log', base=2); ax.set_yscale('log'); plain_log(ax, 'x', NS, [f'{n:,}' for n in NS]); ax.set_xlim(NS[0]/1.2, NS[-1]*1.2); ax.set_ylim(0.4, 22); plain_log(ax, 'y', [0.5, 1, 2, 5], ['0.5', '1', '2', '5'])
ax.set_xlabel('Grid points per side'); ax.set_ylabel('Ratio of errors after 16 steps'); grid(ax); ax.legend(loc='upper left', labelspacing=0.15, borderaxespad=0.0, handlelength=2.2, ncol=1); ax.set_title('Where learning wins and loses')
savepanel(fig, 'f5_f_ratio')

# ---------------- g, h, i  a reaction between the dye and the surrounding fluid: yield against bond dimension, yield over time, and the product field
H3 = 39.0; S3 = H3 - 4.3; Wi = 2*S3 + 2.4 + 7.5; Wg = (174 - Wi - 2*3.6)/2; JR = lambda n: J('react/' + n); got = {}; runs = {}
for f_ in glob.glob(os.path.join(R, 'react', 'react_os*_N4096_Da*.json')):
    d = json.load(open(f_)); Da = int(d['args']['Da']); bond = int(d['args']['chi']); dref = JR(f'react_dense_N4096_Da{Da}.json')
    if d['args'].get('form', 'a') not in ('a', None) or not dref or len(d['steps']) <= 16 or (Da, bond) in runs: continue
    runs[(Da, bond)] = d; got.setdefault(Da, []).append((bond, 100*d['steps'][-1]['product']/dref['steps'][-1]['product']))
DAC = {1: C['tt'], 10: C['tt'], 100: C['tt']}; DLS = {1: '-', 10: '--', 100: ':'}; DAL = {1: 'Reaction at the turnover rate', 10: '10 times faster', 100: '100 times faster'}
fig = panel(Wg, H3); ax = fig.add_subplot()
for Da, mk in ((1, 'v'), (10, 's'), (100, 'o')):
    if Da in got: ax.plot(*zip(*sorted(got[Da])), marker=mk, ls=DLS[Da], color=DAC[Da], label=DAL[Da])
big_ = []
for f_ in glob.glob(os.path.join(R, 'react', 'react_osa*_N16384_Da10.json')):
    d = json.load(open(f_)); dref_ = JR('react_dense_N16384_Da10.json')
    if dref_ and len(d['steps']) > 16: big_.append((int(d['args']['chi']), 100*d['steps'][-1]['product']/dref_['steps'][-1]['product']))
if big_: ax.plot(*zip(*sorted(big_)), marker='s', ls='-.', color=DAC[10], mfc='white', mec=DAC[10], mew=0.8, label='10 times faster, 16,384²')
bs = sorted({b for v_ in got.values() for b, _ in v_}); ax.axhline(100, color=PAL['slate'], lw=0.7); ax.set_xscale('log', base=2); plain_log(ax, 'x', bs, [str(b_) for b_ in bs]); ax.set_xlim(bs[0]/1.15, bs[-1]*1.15); ax.set_ylim(50, 245); ax.set_xlabel('Bond dimension'); ax.set_ylabel('Yield relative to grid (%)'); grid(ax)
ax.legend(loc='upper right', labelspacing=0.15); ax.set_title('Yield against bond dimension')
savepanel(fig, 'f5_g_yield')
fig = panel(Wg, H3); ax = fig.add_subplot(); dref = JR('react_dense_N4096_Da1.json'); ax.plot([s['t'] for s in dref['steps']], [1e3*s['product'] for s in dref['steps']], color=C['grid'], lw=2.0, label='Grid', solid_capstyle='round')
for b_ in bs:
    if (1, b_) in runs: ax.plot([s['t'] for s in runs[(1, b_)]['steps']], [1e3*s['product'] for s in runs[(1, b_)]['steps']], color=bondc(b_), marker={192: 'v', 256: 's', 384: 'D', 512: 'o'}.get(b_, 'o'), ls={192: ':', 256: '-.', 384: '--', 512: '-'}.get(b_, '-'), ms=2.8, markevery=2, label=f'Bond {b_}')
ax.set_xlabel('Time (turnover times)'); ax.set_ylabel('Product, mean (10$^{-3}$)'); ax.set_xticks([0, 2, 4, 6, 8]); ax.set_ylim(0, None); grid(ax); ax.legend(loc='upper left', labelspacing=0.15); ax.set_title('Yield over time, slow reaction')
savepanel(fig, 'f5_h_time')
fig = panel(Wi, H3, layout=None); pg = np.load(os.path.join(R, 'react', 'dense_N4096_Da1_s16_c.npy')).astype(float); pt = np.load(os.path.join(R, 'react', 'os_N4096_Da1_s16_c.npy')).astype(float); vm = float(np.quantile(pg, 0.999)); CM_PROD = LinearSegmentedColormap.from_list('prod', ['#1D4ED8', '#FFFFFF', '#F3C4B1', '#D96B43', '#7A2E17']); cut_ = slice(pg.shape[0]//5, 4*pg.shape[0]//5)
for i, (im, ttl, tone, key) in enumerate(((pg, 'Product on the grid', 'slate', None), (pt, 'Tensor train, bond 192', 'coral', (1, 192)))):
    ax = axmm(fig, i*(S3 + 2.4), 0, S3, S3, frame=True); ax.imshow(im[cut_, cut_].T, origin='lower', cmap=CM_PROD, vmin=-vm/3, vmax=vm, interpolation='bilinear'); ax.set_title(ttl, pad=2.6)
    if key and key in runs: note(ax, 0.04, 0.045, f"yield {100*runs[key]['steps'][-1]['product']/dref['steps'][-1]['product']:.0f}% of the grid", tone=tone, va='bottom')
cbar(fig, 2*S3 + 2.4 + 1.0, 0.0, 1.2, S3, CM_PROD, -vm/3, vm, ticks=[-vm/3, 0, vm], ticklabels=[f'−{vm/3:.2f}', '0', f'{vm:.2f}'], label='Product')
savepanel(fig, 'f5_i_product')

B = Brick('fig6'); B.row([('a', 'f5_a_fields'), ('b', 'f5_b_objects'), ('c', 'f5_c_vorticity')], gutter=3.6, gap=3.0); B.row([('d', 'f5_d_gates'), ('e', 'f5_e_pareto'), ('f', 'f5_f_ratio')], gutter=3.6, gap=3.0)
B.row([('g', 'f5_g_yield'), ('h', 'f5_h_time'), ('i', 'f5_i_product')], gutter=3.6); B.render()
