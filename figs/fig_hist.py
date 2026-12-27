"""Fig. 4 of the paper: a field history carries the distribution.
a, b  one space and one velocity dimension at times 40 and 50: the state of a Fourier grid on 32 x 32 points as stored, its Fourier
interpolant, the distribution read along its field history, and the resolved solution (8,192 x 8,192 points);  c  difference from the
resolved solution against time, state (dashed) and field history (solid), four grids;  d  four dimensions against the finest history;
e  the grid with 32 points per dimension in one, four and six dimensions;  f  state against field history at time 40, every solver.  Data: results/replay (knd_replay.py, replay_analyze.py), results/knd_h/slices."""
import numpy as np, os, glob, json
from style import *
from brick import Brick
for f_ in glob.glob(os.path.join(PANELS, 'hist_*.pdf')): os.remove(f_)
RP = os.path.join(R, 'replay'); SL = os.path.join(R, 'knd_h', 'slices'); S = J('replay/summary.json'); RUN = S['runs']; INK, LR, GR, TTc = C['grid'], PAL['purple'], PAL['amber'], C['tt']
LEG = dict(fontsize=5.4, handlelength=1.9, labelspacing=0.16, borderaxespad=0.1)
def pl(tag, t):
    f = f'{RP}/{tag}_t{t}_xv.npy'; return np.load(f).astype(float) if os.path.exists(f) else None
def own(tag, t):
    per = 20 if 'dt05' in tag else 5; f = f'{SL}/{tag}_s{t*per}_xv.npy'; return np.load(f).astype(float) if os.path.exists(f) else None
Lx, vmax = 10*np.pi, 7.0; T0 = 40

# ---- a, b  pictures in one space and one velocity dimension, where a resolved solution exists (knd_1d.py)
S1 = J('replay/summary_1d.json'); TR = S1['truth']; ST = J('replay/summary_time.json'); TSAT, TB = 35.5, 17.1          # first maximum of the field energy and bounce period 2 pi / sqrt(k E) of the resolved run
st1 = lambda N, t: np.load(f'{SL}/ts70_d1_N{N}_s{t*20}_xv.npy').astype(float); rd1 = lambda N, t: np.load(f'{RP}/pl_ts70_d1_N{N}_t{t}_xv.npy').astype(float)
def finterp(a, M):
    """Fourier interpolant of a periodic array on M x M points (what the Fourier grid represents between its nodes)"""
    n = a.shape[0]; A = np.fft.fftshift(np.fft.fft2(a)); P = np.zeros((M, M), complex); c = M//2; h = n//2; P[c-h:c+h, c-h:c+h] = A; return np.fft.ifft2(np.fft.ifftshift(P)).real*(M/n)**2
def tiles1(name, t, titles):
    N0 = 32; a = st1(N0, t); T = st1(TR, t); ims = [a, finterp(a, 512), rd1(N0, t), T]; sub = 512//N0; e_own = np.linalg.norm(a - T[::sub, ::sub])/np.linalg.norm(T[::sub, ::sub]); e_rd = np.linalg.norm(ims[2] - T)/np.linalg.norm(T); e_rdn = np.linalg.norm(ims[2][::sub, ::sub] - T[::sub, ::sub])/np.linalg.norm(T[::sub, ::sub]); e_fi = np.linalg.norm(ims[1] - T)/np.linalg.norm(T)
    g = 2.4; n = 4; Wt = (174.0 - (n - 1)*g - 9.0)/n; Ht = Wt*0.5; fig = panel(174.0, Ht + (4.4 if titles else 0.6), layout=None); vm = float(T.max())
    for i_, a_ in enumerate(ims):
        ax = axmm(fig, i_*(Wt + g), 0, Wt, Ht, frame=True); ax.imshow(a_.T, origin='lower', extent=(0, Lx, -vmax, vmax), cmap=CM_PLASMA, vmin=0, vmax=vm, aspect='auto', interpolation='nearest' if a_.shape[0] <= 128 else 'bilinear'); ax.set_ylim(-5.2, 5.2)
        if titles: ax.set_title(titles[i_], pad=2.6)
        if i_ == 0: ax.text(0.02, 0.05, '$x$', transform=ax.transAxes, fontsize=5.8, color='white'); ax.text(0.02, 0.86, '$v$', transform=ax.transAxes, fontsize=5.8, color='white'); ax.text(0.98, 0.86, f'time {t}', transform=ax.transAxes, fontsize=5.8, color='white', ha='right', fontweight='bold')
        if i_ in (0, 2): ax.text(0.98, 0.05, f'{100*(e_own if i_ == 0 else e_rdn):.2g}% from the solution', transform=ax.transAxes, fontsize=5.6, color='white', ha='right')        # both at the nodes of the grid
    cbar(fig, n*(Wt + g) - g + 1.6, 2.0, 1.5, Ht - 4.0, CM_PLASMA, 0, vm, label='Distribution', ticks=[0, vm], ticklabels=['0', f'{vm:.2g}'])
    savepanel(fig, name); print(name, 'state at nodes %.1f%%, interpolant %.1f%%, read %.2f%%' % (100*e_own, 100*e_fi, 100*e_rd))
tiles1('hist_a_t40', 40, ['State of the grid, $32\\times32$ points', 'Its Fourier interpolant', 'Read along its field history', 'Resolved solution'])
tiles1('hist_b_t50', 50, None)

# ---- c  one space and one velocity dimension: difference from the resolved solution against time, state (dashed) and field history (solid)
W4 = (174 - 3*3.4)/4; H = 44.0; NS = [32, 64, 128, 256]; NCOL = {32: '#B9C4CF', 64: '#7E8FA1', 128: '#465A70', 256: '#16202B'}; DASH = (0, (2.2, 1.4))
def fmt_time(ax, x1=70):
    ax.set_yscale('log'); ax.set_ylim(0.004, 1500); plain_log(ax, 'y', [0.01, 0.1, 1, 10, 100], ['0.01', '0.1', '1', '10', '100']); ax.set_xlim(29, x1 + 1); ax.set_xticks(range(30, x1 + 1, 10)); grid(ax); ax.set_xlabel(TIME_P)
    ax.axvspan(TSAT, TSAT + TB, color=PAL['slate_xlt'], alpha=0.35, lw=0, zorder=0)                  # lower limit 0.004%: the accuracy to which the solution is verified
fig = panel(W4, H); ax = fig.add_subplot()
for N in NS:
    r = S1['runs'][str(N)]; t = sorted(int(x) for x in r); ax.plot(t, [100*max(r[str(x)]['read'], 1e-6) for x in t], color=NCOL[N], lw=1.1, label=f'{N}', zorder=4); ax.plot(t, [100*r[str(x)]['own'] for x in t], color=NCOL[N], lw=0.8, ls=DASH, zorder=3)
fmt_time(ax); ax.set_ylabel('Difference from the solution (%)')
for N in NS:                                          # the grid side is written at the foot of each curve of the field history, where it passes 0.008%
    r = S1['runs'][str(N)]; t = sorted(int(x) for x in r); y = [max(r[str(x)]['read'], 1e-9) for x in t]; lev = 8e-5; j_ = next((i for i, v in enumerate(y) if v >= lev), 0)
    tx = t[0] if j_ == 0 else t[j_-1] + 2*np.log(lev/y[j_-1])/np.log(y[j_]/y[j_-1]); ax.text(tx + 0.9, 0.0062, str(N), fontsize=5.2, color=NCOL[N] if N > 32 else '#8A99A8', ha='left', va='center', fontweight='bold', zorder=6)
ax.legend([Line2D([], [], color=PAL['axis'], lw=1.1), Line2D([], [], color=PAL['axis'], lw=0.8, ls=DASH)], ['Field history', 'State'], loc='upper left', ncol=2, columnspacing=0.9, **LEG); ax.set_title('Against a resolved solution'); savepanel(fig, 'hist_c_truth')

# ---- d  four dimensions: Fourier grids and a low-rank solver against the distribution read along the finest history
def series(tag):
    r = (ST or {}).get('runs', {}).get(tag) or {}; t = sorted(int(x) for x in r if 'own' in r[x]); return t, [100*max(r[str(x)]['read'], 1e-6) for x in t], [100*r[str(x)]['own'] for x in t]
fig = panel(W4, H); ax = fig.add_subplot(); X4 = 60
for tag, lab, col in (('ts70_d2_spec_N32', 'Grid, $32^4$', NCOL[32]), ('ts70_d2_spec_N64', 'Grid, $64^4$', NCOL[64]), ('ts70_d2_spec_N128', 'Grid, $128^4$', NCOL[128]), ('ts70_d2_dlra_N64_r64', 'Low rank, $64^4$', LR)):
    t, rd, ow = series(tag); t = [x for x in t if x <= X4]
    if t: ax.plot(t, rd[:len(t)], color=col, lw=1.1, label=lab, zorder=4); ax.plot(t, ow[:len(t)], color=col, lw=0.8, ls=DASH, zorder=3)
fmt_time(ax, 60); ax.set_xlim(29, X4 + 1); ax.set_ylabel('Difference from reference (%)'); ax.legend(loc='upper left', ncol=2, columnspacing=0.7, **{**LEG, 'fontsize': 5.0, 'handlelength': 1.4}); ax.set_title('Four dimensions'); savepanel(fig, 'hist_d_time4')

# ---- e  the grid with 32 points per dimension in one, four and six dimensions
fig = panel(W4, H); ax = fig.add_subplot(); X6 = 46; r = S1['runs']['32']; t = [x for x in sorted(int(x) for x in r) if x <= X4]
ax.plot(t, [100*r[str(x)]['read'] for x in t], color=INK, lw=1.1, label='1D, resolved solution', zorder=4); ax.plot(t, [100*r[str(x)]['own'] for x in t], color=INK, lw=0.8, ls=DASH, zorder=3)
for tag, lab, col, xm in (('ts70_d2_spec_N32', '4D', GR, X4), ('ts70_d3_spec_N32', '6D', TTc, X6)):
    t, rd, ow = series(tag); t = [x for x in t if x <= xm]
    if t: ax.plot(t, rd[:len(t)], color=col, lw=0, marker='o', ms=2.8, label=lab, zorder=6); ax.plot(t, ow[:len(t)], color=col, lw=0, marker='o', ms=3.4, mfc='white', mec=col, mew=0.8, zorder=6)
fmt_time(ax, 60); ax.set_xlim(29, X4 + 1); ax.set_ylim(0.004, 1500); ax.set_ylabel('Difference from reference (%)'); ax.legend(loc='lower right', **LEG); ax.set_title('32 points per dimension'); savepanel(fig, 'hist_e_dims')

# ---- f  state against field history at time 40, every solver
fig = panel(W4, H); ax = fig.add_subplot(); ax.plot([1e-3, 200], [1e-3, 200], color=PAL['slate_lt'], lw=0.8, zorder=1)
for tag, r in RUN.items():
    q = r.get(str(T0)) or {}
    if 'own' not in q or q['rep_n'] <= 0: continue
    col = INK if 'spec' in tag else (LR if 'dlra' in tag else TTc); ax.plot([100*q['own']], [100*max(q['rep_n'], 2e-5)], marker='s' if '_d3_' in tag else 'o', color=col, ms=4.2, ls='none', zorder=4, mec='white', mew=0.4)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(1, 100); ax.set_ylim(0.03, 100); plain_log(ax, 'x', [1, 10, 100], ['1', '10', '100']); plain_log(ax, 'y', [0.1, 1, 10, 100], ['0.1', '1', '10', '100']); grid(ax, 'both')
ax.set_xlabel('State, difference (%)'); ax.set_ylabel('Field history, difference (%)')
h = [Line2D([], [], marker='o', color=c_, ls='none', ms=4) for c_ in (INK, LR, TTc)] + [Line2D([], [], marker=m_, color=PAL['axis'], ls='none', ms=4) for m_ in ('o', 's')]
ax.legend(h, ['Grid, Fourier', 'Low rank', 'Tensor train', '4D', '6D'], loc='lower right', ncol=1, **LEG); ax.set_title(f'Time {T0}'); savepanel(fig, 'hist_f_scatter')

B = Brick('fig_hist'); B.row([('a', 'hist_a_t40')], gap=1.2); B.row([('b', 'hist_b_t50')], gap=3.0)
B.row([('c', 'hist_c_truth'), ('d', 'hist_d_time4'), ('e', 'hist_e_dims'), ('f', 'hist_f_scatter')], gutter=3.4); B.render()
