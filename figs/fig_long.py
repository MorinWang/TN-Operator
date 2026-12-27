"""Extended Data Fig. 4: long runs in phase space. Grids with exact Fourier interpolation against tensor trains with
multilinear pull-back, past the saturation of the two-stream instability (to time 150) in four dimensions and in six.
a  electric energy against time, 4D;  b  phase-space slices (x_1, v_1) at times 50, 100, 150;  c  electric energy, 6D."""
import numpy as np, os
from style import *
from brick import Brick

KN = os.path.join(R, 'knd'); run = lambda t: J(f'knd/{t}.json')
def series(t):
    d = run(t)
    if d is None: return None, None
    return np.array([s['t'] for s in d['steps']]), np.array([s['ee'] for s in d['steps']])
def sl(tag, n):
    f = os.path.join(KN, 'slices', f'{tag}_s{n}_xv.npy'); return np.load(f) if os.path.exists(f) else None
INK = PAL['ink']; LSG = {64: (0, (1, 1.2)), 128: (0, (4, 1.5)), 256: '-'}

# ---- a  four dimensions: electric energy to time 150
W1 = 85.0; H1 = 50.0; fig = panel(W1, H1); ax = fig.add_subplot()
for n in (64, 128, 256):
    t, e = series(f'ts_obl_d2_spec_N{n}_long')
    if t is not None: ax.semilogy(t, e, color=INK, ls=LSG[n], lw=1.0 if n < 256 else 1.4, label=f'Grid, Fourier, {n}', zorder=5 if n == 256 else 4)
for c in (64, 96, 128, 192, 256):
    t, e = series(f'ts_obl_d2_pairs_N1024_r{c}_long')
    if t is not None and t[-1] >= 60: ax.semilogy(t, e, color=bondc(c), lw=1.0, label=f'Tensor train, 1,024, bond {c}' + ('' if t[-1] >= 149 else f', to time {t[-1]:.0f}'), zorder=3)
t, e = series('ts_obl_d2_dense_N128_long')
if t is not None: ax.semilogy(t, e, color=PAL['slate'], lw=1.0, ls='-.', label='Grid, multilinear, 128', zorder=4)
t, e = series('ts_obl_d2_pairs_N128_r128_cubic_long')
if t is not None: ax.semilogy(t, e, color=PAL['blue'], lw=1.3, label='Tensor train, cubic, 128, bond 128' + ('' if t[-1] >= 149 else f', to time {t[-1]:.0f}'), zorder=6)
t, e = series('ts_obl_d2_pairs_N128_r128_long')
if t is not None: ax.semilogy(t, e, color=PAL['teal_lt'], lw=1.2, ls=(0, (2, 1)), label='Tensor train, 128, bond 128' + ('' if t[-1] >= 149 else f', to time {t[-1]:.0f}'), zorder=4)
ax.set_xlim(0, 150); ax.set_xticks([0, 50, 100, 150]); ax.set_ylim(1e-5, 3e2); plain_log(ax, 'y', [1e-2, 1, 100], ['0.01', '1', '100'])
ax.set_xlabel(TIME_P); ax.set_ylabel('Electric energy'); grid(ax); ax.legend(loc='lower left', fontsize=5.2, labelspacing=0.12, handlelength=1.8, ncol=2, columnspacing=0.8)
ax.set_title('Two-stream past saturation, 4D'); savepanel(fig, 'long_a_energy')

# ---- b  slices at three times (rows) for the Fourier grid and tensor trains on 1,024 points per axis (columns)
gref = 'ts_obl_d2_spec_N256_long' if sl('ts_obl_d2_spec_N256_long', 750) is not None else 'ts_obl_d2_spec_N128_long'
cols = [(gref, 'Grid, Fourier, ' + gref.split('_N')[1].split('_')[0] + ' per axis'), ('ts_obl_d2_pairs_N128_r128_cubic_long', 'Tensor train, cubic, 128 per axis, bond 128')] + [(f'ts_obl_d2_pairs_N1024_r{c}_long', f'Tensor train, 1,024 per axis, bond {c}') for c in (64, 256)]
cols = [c for c in cols if sl(c[0], 750) is not None]; steps = (250, 500, 750)
W2 = 174.0; lw_ = 9.0; gap = 1.8; cbw = 9.0; tw = (W2 - lw_ - cbw - (len(cols) - 1)*gap)/max(1, len(cols)); th = 0.55*tw; H2 = 3*(th + gap) + 5.0
fig = panel(W2, H2, layout=None); vmax = float(np.percentile(sl(gref, 250), 99.8))
for j, (tag, name) in enumerate(cols):
    for i, n in enumerate(steps):
        y0 = H2 - 4.6 - (i + 1)*(th + gap) + gap; a = axmm(fig, lw_ + j*(tw + gap), y0, tw, th, frame=True); s_ = sl(tag, n)
        a.imshow(s_.T, origin='lower', cmap=CM_PLASMA, vmin=0, vmax=vmax, interpolation='bilinear', aspect='auto')
        if i == 0: a.set_title(name, fontsize=5.8, pad=1.8, color=INK if 'Grid' in name else (PAL['blue'] if 'cubic' in name else PAL['teal']))
        if j == 0: fig.text((lw_ - 1.2)/W2, (y0 + th/2)/H2, f'time {n*0.2:.0f}', ha='right', va='center', fontsize=5.8, rotation=90)
cbar(fig, W2 - cbw + 2.0, 3.0, 1.5, H2 - 10.0, CM_PLASMA, 0, vmax, label='$f$ in the ($x_1$, $v_1$) plane', ticks=[0, vmax], ticklabels=['0', 'max'])
savepanel(fig, 'long_b_slices')

# ---- c  six dimensions: electric energy past saturation, Fourier grid on 32 points per axis and tensor train on 256
fig = panel(W1, H1); ax = fig.add_subplot()
t, e = series('ts_obl_d3_spec_N32_long')
if t is not None: ax.semilogy(t, e, color=INK, lw=1.4, label='Grid, Fourier, 32 per axis')
for tag, lab, col in (('ts_obl_d3_pairs_N256_r64_long', 'Tensor train, 256, bond 64', bondc(64)), ('ts_obl_d3_pairs_N64_r64_cubic_long', 'Tensor train, cubic, 64, bond 64', PAL['blue'])):
    t, e = series(tag)
    if t is not None: ax.semilogy(t, e, color=col, lw=1.0, label=lab + ('' if t[-1] >= 99 else f', to time {t[-1]:.0f}'))
ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_ylim(1e-3, 1e4); plain_log(ax, 'y', [1e-2, 1, 100, 1e4], ['0.01', '1', '100', '10,000'])
ax.set_xlabel(TIME_P); ax.set_ylabel('Electric energy'); grid(ax); ax.legend(loc='lower right', fontsize=5.2, labelspacing=0.12, handlelength=1.8)
ax.set_title('Two-stream past saturation, 6D'); savepanel(fig, 'long_c_energy6')

B = Brick('fig_long'); B.row([('a', 'long_a_energy'), ('b', 'long_c_energy6')], gutter=3.6).row([('c', 'long_b_slices')]); B.render()
