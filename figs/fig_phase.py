"""Fig. 5 of the paper: phase space in four and six dimensions on one page.
a  4D two-stream slices (panel of fig4p.py);  b  6D Landau slices and  c  6D two-stream slices (panels of fig_knd.py);
d  Landau damping in 6D (panel of fig_knd.py);  e  saturation energy against resolution in 4D for the three states;
f  numbers stored in six dimensions;  g  time per step against numbers stored for the converged runs.
Run fig4p.py and fig_knd.py first: they export the panels reused here. Colours: grids ink, tensor trains teal, low-rank solver purple."""
import numpy as np, os, glob
from style import *
from brick import Brick
for f_ in glob.glob(os.path.join(PANELS, 'phase_*.pdf')): os.remove(f_)
run = lambda t: J(f'knd/{t}.json'); INK, TT, LR, RED = C['grid'], C['tt'], PAL['purple'], PAL['red']
RUNS = (J('knd/summary.json') or dict(runs={}))['runs']
LEG = dict(fontsize=5.4, handlelength=1.7, labelspacing=0.14, borderaxespad=0.1); hollow = lambda col: dict(mfc='white', mec=col, mew=0.8)
fin = lambda t: run(t) is not None and bool(run(t).get('finished'))
first = lambda tags: next((t for t in tags if fin(t)), None)
peak = lambda t: float(max(s['ee'] for s in run(t)['steps']))
sec = lambda t: float(np.mean(run(t)['sec']))        # means, as quoted in the text for the grids and the tensor trains
TIM = J('knd/timing_alone.json') or {}                     # times measured with no other job on the card (knd_timing.sh), where they exist
def tsec(t):
    import re
    m = re.match(r'ts_obl_d(\d)_dlra_N(\d+)_r(\d+)', t); k = f'dlra_d{m.group(1)}_N{m.group(2)}_r{m.group(3)}_n4' if m else None      # the low-rank runs and the Fourier grids were timed alone
    g = re.match(r'ts_obl_d(\d)_spec_N(\d+)$', t); k = f'spec_d{g.group(1)}_N{g.group(2)}' if g else k
    if 'pairs' in t:                                                           # tensor trains: timed alone on the card (q_excl.sh; in four dimensions the last steps of the run without renormalization, at the full bond dimension)
        p4, p6 = J('knd_h/ts_obl_d2_pairs_N128_r128_cubic_norenorm.json'), J('knd_t/tt_d3_N64_r64_cubic.json')
        if '_d2_' in t and p4 and p4.get('finished'): return float(np.median(p4['sec'][-10:]))
        if '_d3_' in t and p6: return float(np.median(p6['sec'][2:]))
    return TIM[k]['sec'] if k in TIM else sec(t)
W4 = (174 - 3*3.4)/4; H = 45.0

# ---- e  four dimensions: electric energy at saturation against resolution
fig = panel(W4, H); ax = fig.add_subplot()
q = [(n, peak(f'ts_obl_d2_pairs_N{n}_r128')) for n in (128, 256, 512, 1024, 2048, 4096, 8192) if fin(f'ts_obl_d2_pairs_N{n}_r128')]
ax.plot(*zip(*q), marker='o', color=TT, label='Tensor train, multilinear', zorder=4)
q = [(n, peak(f'ts_obl_d2_pairs_N{n}_r128_cubic')) for n in (64, 128, 256) if run(f'ts_obl_d2_pairs_N{n}_r128_cubic') and run(f'ts_obl_d2_pairs_N{n}_r128_cubic')['steps'][-1]['t'] >= 40]
ax.plot(*zip(*q), marker='s', ls=':', color=TT, ms=3.6, label='Tensor train, cubic', zorder=6)
q = [(n, peak(g)) for n in (64, 128, 256) for g in [first([f'ts_obl_d2_dlra_N{n}_r128_n4', f'ts_obl_d2_dlra_N{n}_r128_n4e'])] if g]
if q: ax.plot(*zip(*q), marker='^', ls='--', color=LR, ms=3.8, label='Low rank, 128', zorder=7)
q = [(n, peak(f'ts_obl_d2_spec_N{n}')) for n in (64, 128, 256) if fin(f'ts_obl_d2_spec_N{n}')]
ax.plot(*zip(*q), marker='D', ls='none', color=INK, ms=5.2, label='Grid, Fourier', zorder=5, **hollow(INK))
q = [(n, peak(f'ts_obl_d2_dense_N{n}')) for n in (64, 128) if fin(f'ts_obl_d2_dense_N{n}')]
if q: ax.plot(*zip(*q), 'o-', color=INK, ms=4.2, label='Grid, multilinear', zorder=3)
ax.set_xscale('log', base=2); plain_log(ax, 'x', [64, 256, 1024, 8192], ['64', '256', '1,024', '8,192']); ax.set_xlim(52, 10000); ax.set_xlabel('Points per dimension'); grid(ax)
ax.set_ylim(40, 125); ax.set_ylabel('Electric energy at saturation'); ax.legend(loc='lower right', **LEG); ax.set_title('Two-stream, 4D')
savepanel(fig, 'phase_e_resol')

# ---- f  six dimensions: numbers stored against resolution
fig = panel(W4, H); ax = fig.add_subplot(); Ns = np.array([32., 8192.])
ax.loglog(Ns, Ns**6, color=INK, lw=1.0, label='Grid')
ax.loglog(Ns, 2*Ns**3*32, color=LR, lw=1.0, ls='--', label='Low rank, 32')
q = sorted((o['N'], o['params_max']) for k_, o in RUNS.items() if k_.startswith('lin_sum_d3_pairs') and k_.endswith('_r64') and o.get('finished'))
ax.loglog(*zip(*q), marker='^', color=TT, label='Tensor train, Landau')
q = [(n, max(s['params'] for s in run(f'ts_obl_d3_pairs_N{n}_r64_cubic')['steps'])) for n in (32, 64, 128) if run(f'ts_obl_d3_pairs_N{n}_r64_cubic')]
ax.loglog(*zip(*q), marker='s', ls=':', color=TT, ms=3.6, label='Tensor train, two-stream')
q = [(n, run(g)['params']) for n in (32, 64, 128) for g in [first([f'ts_obl_d3_dlra_N{n}_r32_n4', f'ts_obl_d3_dlra_N{n}_r32'])] if g]
if q: ax.loglog(*zip(*q), marker='^', ls='none', color=LR, ms=3.8)
ax.axhline(40*2**30/8, color=RED, lw=0.72, ls='--'); ax.text(7000, 40*2**30/8/2.4, 'one GPU, 40 GB', fontsize=5.4, fontweight='bold', color=RED, ha='right', va='top')
ax.set_xscale('log', base=2); plain_log(ax, 'x', [32, 256, 2048], ['32', '256', '2,048']); ax.set_xlim(26, 10000); ax.set_xlabel('Points per dimension'); grid(ax)
ax.set_ylim(1e3, 1e34); ax.set_yticks([1e3, 1e9, 1e15, 1e21]); ax.minorticks_off(); ax.set_ylabel('Numbers stored'); ax.legend(loc='upper left', **LEG); ax.set_title('Storage, 6D')
savepanel(fig, 'phase_f_storage')

# ---- g  time per step against numbers stored, for the runs that reach the converged saturation energy
fig = panel(W4, H); ax = fig.add_subplot()
rows = {'4D': [('Grid', INK, 'ts_obl_d2_spec_N64', 64.**4), ('Low rank', LR, first(['ts_obl_d2_dlra_N128_r128_n4', 'ts_obl_d2_dlra_N128_r128_n4e']), None), ('Tensor train', TT, 'ts_obl_d2_pairs_N128_r128_cubic', None)],
        '6D': [('Grid', INK, 'ts_obl_d3_spec_N32', 32.**6), ('Low rank', LR, first(['ts_obl_d3_dlra_N64_r32_n4', 'ts_obl_d3_dlra_N64_r32']), None), ('Tensor train', TT, 'ts_obl_d3_pairs_N64_r64_cubic', None)]}
for dim, mk in (('4D', 's'), ('6D', '^')):
    pts = []
    for lab, col, g, npar in rows[dim]:
        if not g or run(g) is None: continue
        d_ = run(g); par = npar or d_.get('params') or max(s['params'] for s in d_['steps']); pts.append((par, tsec(g), col))
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=PAL['slate_lt'], lw=0.8, ls='-' if dim == '4D' else ':', zorder=2)
    for par, s_, col in pts: ax.plot([par], [s_], marker=mk, color=col, ms=5.0, ls='none', zorder=4)
from matplotlib.lines import Line2D
h1 = [Line2D([], [], color=c_, marker='o', ls='none', ms=4) for c_ in (INK, LR, TT)]; h2 = [Line2D([], [], color=PAL['axis'], marker=m_, ls=l_, ms=4, lw=0.8) for m_, l_ in (('s', '-'), ('^', ':'))]
l1 = ax.legend(h1, ['Grid, Fourier', 'Low rank', 'Tensor train'], loc='upper right', **LEG); ax.add_artist(l1); ax.legend(h2, ['4D', '6D'], loc='lower left', **LEG)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(3e4, 1e10); ax.set_ylim(0.01, 300); plain_log(ax, 'y', [0.01, 0.1, 1, 10, 100], ['0.01', '0.1', '1', '10', '100']); ax.set_xticks([1e5, 1e7, 1e9]); ax.minorticks_off()
ax.set_xlabel('Numbers stored'); ax.set_ylabel('Time per step (s)'); grid(ax); ax.set_title('Cost at the converged energy')
savepanel(fig, 'phase_g_cost')

B = Brick('fig_phase'); B.row([('a', 'f4p_a_slices')], gap=3.0); B.row([('b', 'knd_a_landau'), ('c', 'knd_b_twostream')], gutter=3.6, gap=3.0)
B.row([('d', 'knd_c_landau'), ('e', 'phase_e_resol'), ('f', 'phase_f_storage'), ('g', 'phase_g_cost')], gutter=3.4); B.render()
