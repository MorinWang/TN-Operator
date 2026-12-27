"""Extended Data Fig. 7: the tensor train against a dynamical low-rank solver (position split from velocity, knd_dlra.py)
and against grids with exact Fourier interpolation (knd_spectral.py), for the two-stream instability in four and six
dimensions and for Landau damping in six.
a  4D electric energy to time 50;  b  difference from the Fourier grid against the rank;  c  4D energy to time 150;
d  slices (x_1, v_1) at time 50;  e  6D electric energy;  f  6D energy to time 100;  g  Landau damping in 6D;  h  time against rank.
Colours: grids ink, tensor trains teal, low-rank solver purple (darker = higher rank)."""
import numpy as np, os, glob
from style import *
from brick import Brick
for f_ in glob.glob(os.path.join(PANELS, 'dlra_*.pdf')): os.remove(f_)
K = os.path.join(R, 'knd'); run = lambda t: J(f'knd/{t}.json'); INK, TT, LR = C['grid'], C['tt'], PAL['purple']
LEG = dict(fontsize=5.4, handlelength=1.7, labelspacing=0.16, borderaxespad=0.1)
def series(t, key='ee'):
    d = run(t); return (None, None) if d is None else (np.array([s['t'] for s in d['steps']]), np.array([s[key] for s in d['steps']]))
def sl(tag, n):
    f = os.path.join(K, 'slices', f'{tag}_s{n}_xv.npy'); return np.load(f).astype(float) if os.path.exists(f) else None
def lrc(r, lo=16, hi=256):
    import matplotlib.colors as mc
    a = (np.log2(r) - np.log2(lo))/(np.log2(hi) - np.log2(lo)); c0 = np.array(mc.to_rgb('#D9C7F2')); c1 = np.array(mc.to_rgb('#4C1D95')); return tuple(c0 + a*(c1 - c0))
def first(tags): return next((t for t in tags if run(t) is not None and run(t).get('finished')), None)
def lr_tag(d, N, r, long=False):
    """the run with the smallest integrator step that finished"""
    base = f'ts_obl_d{d}_dlra_N{N}_r{r}'; sfx = '_long' if long else ''
    return first([f'{base}_n8{sfx}', f'{base}_n4{sfx}', f'{base}_n4e', f'{base}{sfx}'] if not long else [f'{base}_n4_long', f'{base}_long'])
W4, H4 = 43.0, 38.0

# ---- a  four dimensions, electric energy to time 50 on 128^4 points
fig = panel(W4, H4); ax = fig.add_subplot()
t, e = series('ts_obl_d2_spec_N128_dt05'); ax.semilogy(t, e, color=INK, lw=1.6, label='Grid, Fourier', zorder=3)
for r in (32, 64, 128):
    g = lr_tag(2, 128, r)
    if g: t, e = series(g); ax.semilogy(t, e, color=lrc(r), lw=1.0, ls='--' if r < 128 else '-', label=f'Low rank, {r}', zorder=4)
t, e = series('ts_obl_d2_pairs_N128_r128_cubic')
if t is not None: ax.semilogy(t, e, color=TT, lw=1.0, ls=(0, (3, 1.2)), label='Tensor train, cubic', zorder=5)
ax.set_yscale('linear'); ax.set_xlim(28, 50); ax.set_ylim(0, 135); ax.set_xlabel(TIME_P); ax.set_ylabel('Electric energy'); grid(ax); ax.legend(loc='lower right', **LEG); ax.set_title('Two-stream, 4D, 128 per axis')
savepanel(fig, 'dlra_a_energy4')

# ---- b  difference from the Fourier grid with a quarter of the time step, at time 40, against the rank
fig = panel(W4, H4); ax = fig.add_subplot()
def err40(d, N, r):
    for g in (f'ts_obl_d{d}_dlra_N{N}_r{r}_n4e', f'ts_obl_d{d}_dlra_N{N}_r{r}_n4', f'ts_obl_d{d}_dlra_N{N}_r{r}_e'):
        dd = run(g)
        if dd and dd.get('finished') and 'ref' in (dd['args'].get('ref') or '') + 'ref' and dd['args'].get('ref_mult', 1) == 4:
            s = [x for x in dd['steps'] if abs(x['t'] - 40) < 1e-6]
            if s and 'err_ref' in s[0]: return 100*s[0]['err_ref']
    return None
for (d, N, mk, lab) in ((2, 64, 's', '4D, 64 per axis'), (2, 128, 'D', '4D, 128 per axis'), (3, 32, '^', '6D, 32 per axis')):
    q = [(r, err40(d, N, r)) for r in (16, 32, 64, 128, 256)]; q = [(r, e_) for r, e_ in q if e_ is not None]
    if q: ax.loglog(*zip(*q), marker=mk, color=LR, ls='-' if d == 2 else ':', label=lab)
ax.set_xscale('log', base=2); plain_log(ax, 'x', [16, 32, 64, 128, 256], ['16', '32', '64', '128', '256']); plain_log(ax, 'y', [1, 3, 10, 30], ['1', '3', '10', '30'])
ax.set_xlabel('Rank'); ax.set_ylabel('Difference from grid (%)'); grid(ax); ax.legend(loc='upper right', **LEG); ax.set_title('Low rank at time 40')
savepanel(fig, 'dlra_b_rank')

# ---- c  four dimensions past saturation
fig = panel(W4, H4); ax = fig.add_subplot()
t, e = series('ts_obl_d2_spec_N128_long'); ax.semilogy(t, e, color=INK, lw=1.6, label='Grid, Fourier', zorder=3)
for r in (128, 256):
    g = lr_tag(2, 128, r, long=True)
    if g: t, e = series(g); ax.semilogy(t, e, color=lrc(r), lw=1.0, label=f'Low rank, {r}', zorder=4)
t, e = series('ts_obl_d2_pairs_N128_r128_cubic_long')
if t is not None: ax.semilogy(t, e, color=TT, lw=1.0, ls=(0, (3, 1.2)), label='Tensor train, cubic', zorder=5)
ax.set_xlim(0, 150); ax.set_ylim(1, 300); ax.set_xlabel(TIME_P); ax.set_ylabel('Electric energy'); grid(ax); ax.legend(loc='lower center', **LEG); ax.set_title('Past saturation, 4D')
savepanel(fig, 'dlra_c_long4')

# ---- d  slices at time 50
cols = [('ts_obl_d2_spec_N128_long', 'Grid'), (lr_tag(2, 128, 128, long=True) or lr_tag(2, 128, 128), 'Low rank'), ('ts_obl_d2_pairs_N128_r128_cubic_long', 'Tensor train')]
fig = panel(W4, H4, layout=None); vmax = None
for i, (g, lab) in enumerate(cols):
    a_ = sl(g, 250) if g else None; ax = axmm(fig, 4.2 + i*13.0, 6.2, 12.0, 24.5, frame=True)
    if a_ is not None:
        vmax = vmax or float(a_.max()); ax.imshow(a_.T, origin='lower', cmap=CM_PLASMA, vmin=0, vmax=vmax, aspect='auto', interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([]); image_frame(ax); ax.set_title(lab, fontsize=5.6, pad=2.0)
    if i == 0: ax.set_ylabel('Velocity $v_1$', fontsize=5.8)
    ax.set_xlabel('Position $x_1$', fontsize=5.8)
fig.text(0.53, 0.995, 'Time 50, 4D, 128 per axis', ha='center', va='top', fontsize=6.6, fontweight='bold')
savepanel(fig, 'dlra_d_slices')

# ---- e  six dimensions, electric energy to time 50
fig = panel(W4, H4); ax = fig.add_subplot()
t, e = series('ts_obl_d3_spec_N32_dt05')
if t is None: t, e = series('ts_obl_d3_spec_N32')
ax.semilogy(t, e, color=INK, lw=1.6, label='Grid, Fourier, 32', zorder=3)
for r in (16, 32, 64):
    g = lr_tag(3, 64, r)
    if g: t, e = series(g); ax.semilogy(t, e, color=lrc(r), lw=1.0, ls='--' if r < 64 else '-', label=f'Low rank, 64, rank {r}', zorder=4)
t, e = series('ts_obl_d3_pairs_N64_r64_cubic')
if t is not None: ax.semilogy(t, e, color=TT, lw=1.0, ls=(0, (3, 1.2)), label='Tensor train, cubic, 64', zorder=5)
ax.set_yscale('linear'); ax.set_xlim(28, 50); ax.set_ylim(0, 4200); ax.set_yticks([0, 1000, 2000, 3000, 4000]); ax.set_yticklabels(['0', '1,000', '2,000', '3,000', '4,000']); ax.set_xlabel(TIME_P); ax.set_ylabel('Electric energy'); grid(ax); ax.legend(loc='lower right', **LEG); ax.set_title('Two-stream, 6D')
savepanel(fig, 'dlra_e_energy6')

# ---- f  six dimensions past saturation
fig = panel(W4, H4); ax = fig.add_subplot()
t, e = series('ts_obl_d3_spec_N32_long'); ax.semilogy(t, e, color=INK, lw=1.6, label='Grid, Fourier, 32', zorder=3)
for r in (64, 128):
    g = lr_tag(3, 64, r, long=True)
    if g: t, e = series(g); ax.semilogy(t, e, color=lrc(r), lw=1.0, label=f'Low rank, 64, rank {r}', zorder=4)
t, e = series('ts_obl_d3_pairs_N64_r64_cubic_long')
if t is not None: ax.semilogy(t, e, color=TT, lw=1.0, ls=(0, (3, 1.2)), label='Tensor train, cubic, 64', zorder=5)
ax.set_xlim(0, 100); ax.set_ylim(100, 9000); ax.set_xlabel(TIME_P); ax.set_ylabel('Electric energy'); grid(ax); ax.legend(loc='lower center', **LEG); ax.set_title('Past saturation, 6D')
savepanel(fig, 'dlra_f_long6')

# ---- g  Landau damping in six dimensions
fig = panel(W4, H4); ax = fig.add_subplot(); th = (J('knd/summary.json') or {}).get('theory', {}).get('landau_k0.5', {}).get('gamma', -0.1534)
for N, ls in ((32, ':'), (64, '--'), (128, '-')):
    g = first([f'lin_sum_d3_dlra_N{N}_r16_n4', f'lin_sum_d3_dlra_N{N}_r16'])
    if g: t, e = series(g); ax.semilogy(t, e/e[0], color=LR, lw=0.9, ls=ls, label=f'Low rank, {N} per axis', zorder=4)
t, e = series('lin_sum_d3_pairs_N1024_r64_long')
if t is not None: ax.semilogy(t, e/e[0], color=TT, lw=0.9, label='Tensor train, 1,024', zorder=3)
tt_ = np.linspace(0, 60, 50); ax.semilogy(tt_, 1.7*np.exp(2*th*tt_), color=PAL['slate'], ls='--', lw=0.9, label='Theory')
ax.set_xlim(0, 60); ax.set_ylim(1e-13, 5); ax.set_yticks([1e-12, 1e-9, 1e-6, 1e-3, 1]); ax.minorticks_off(); ax.set_xlabel(TIME_P); ax.set_ylabel('Electric energy (relative)'); grid(ax); ax.legend(loc='lower left', **LEG); ax.set_title('Landau damping, 6D')
savepanel(fig, 'dlra_g_landau')

# ---- h  time per step of 0.2 against the numbers stored, measured with no other job on the card (knd_timing.sh)
fig = panel(W4, H4); ax = fig.add_subplot(); TIM = J('knd/timing_alone.json') or {}
for (d, N, mk, lab) in ((2, 128, 'D', '4D, 128 per axis'), (2, 256, 's', '4D, 256 per axis'), (3, 64, '^', '6D, 64 per axis'), (3, 128, 'v', '6D, 128 per axis')):
    q = [(TIM[k]['params'], TIM[k]['sec']) for r in (16, 32, 64, 128, 256) for k in [f'dlra_d{d}_N{N}_r{r}_n4'] if k in TIM]
    if q: ax.loglog(*zip(*q), marker=mk, color=LR, ls='-' if d == 2 else ':', label=lab)
ax.set_xlim(3e5, 3e8); ax.set_ylim(0.02, 30); plain_log(ax, 'y', [0.1, 1, 10], ['0.1', '1', '10']); ax.set_xticks([1e6, 1e7, 1e8]); ax.minorticks_off(); ax.set_xlabel('Numbers stored'); ax.set_ylabel('Time per step (s)'); grid(ax); ax.legend(loc='upper left', **LEG); ax.set_title('Cost of the low-rank solver')
savepanel(fig, 'dlra_h_cost')

B = Brick('fig_dlra'); B.row([('a', 'dlra_a_energy4'), ('b', 'dlra_b_rank'), ('c', 'dlra_c_long4'), ('d', 'dlra_d_slices')], gutter=3.4, gap=3.0)
B.row([('e', 'dlra_e_energy6'), ('f', 'dlra_f_long6'), ('g', 'dlra_g_landau'), ('h', 'dlra_h_cost')], gutter=3.4); B.render()
