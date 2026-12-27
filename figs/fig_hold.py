"""Fig. 5 of the paper: what a field costs when it is held.
a  the dye as a tensor train (panel of fig1.py);  b  numbers stored through the mixing time against eight times the front length;
c  numbers stored against front length for the tensor train and for wavelets, four grids and 40 time units (dye_long.py);
d  grid, least-squares form and standard form (panel of fig3.py);  e  control of the two forms at equal sampling (q_stab.sh);
f  saturation energy against resolution,  g  time against numbers stored in phase space (panels of fig_phase.py).
Run fig1.py, fig3.py and fig_phase.py first: they export the panels reused here."""
import numpy as np, os, glob
from style import *
from brick import Brick
for f_ in glob.glob(os.path.join(PANELS, 'hold_*.pdf')): os.remove(f_)
TT, WV, INK = C['tt'], PAL['amber'], C['grid']; LEG = dict(fontsize=5.4, handlelength=1.6, labelspacing=0.16, borderaxespad=0.1)
NS = [n for n in (512, 1024, 2048, 4096) if J(f'dye_long/long_N{n}.json')]; LG = {n: J(f'dye_long/long_N{n}.json') for n in NS}
SH = {512: '#8FD0C7', 1024: '#3FA79B', 2048: '#0F766E', 4096: '#06403B'}; MK = {512: 'v', 1024: 'o', 2048: 'D', 4096: 's'}
st = lambda n: [s for s in LG[n]['steps'] if 'storage' in s]
W3 = (174 - 2*3.6)/3; H = 46.0

# ---- b  numbers stored at 3% error through the mixing time (lines) and eight times the front length (dashed)
fig = panel(W3, H); ax = fig.add_subplot(); rat = []
for n in NS:
    S = st(n); t = [s['t'] for s in S]; y = np.array([s['storage']['0.03']['tt_svd'] for s in S]); fr = np.array([s['front_cells'] for s in S]); rat += list(y/fr)
    ax.plot(t, y, color=SH[n], marker=MK[n], ms=2.6, label=f'{n:,}²', zorder=4); ax.plot(t, np.median(y/fr)*fr, color=SH[n], ls=(0, (2.2, 1.4)), lw=0.8, zorder=3)
ax.set_yscale('log'); ax.set_xlim(-1, 41); ax.set_xticks([0, 10, 20, 30, 40]); ax.set_xlabel('Time (turnover times)'); ax.set_ylabel('Numbers stored'); grid(ax)
l1 = ax.legend(loc='lower right', ncol=2, columnspacing=0.8, **LEG); ax.add_artist(l1)
ax.legend([Line2D([], [], color=PAL['axis'], lw=1.0), Line2D([], [], color=PAL['axis'], lw=0.8, ls=(0, (2.2, 1.4)))], ['Tensor train', 'Front length × constant'], loc='lower right', bbox_to_anchor=(1.0, 0.25), **LEG)
ax.set_title('Through the mixing time'); savepanel(fig, 'hold_b_mix'); rat = np.array(rat)
print('tensor train numbers per front cell: min %.2f max %.2f median %.2f' % (rat.min(), rat.max(), np.median(rat)))
for n in NS:
    S = st(n); fr = np.array([s['front_cells'] for s in LG[n]['steps']]); print(n, 'front start %.0f peak %.0f (t=%.1f) end %.0f | variance left %.2f' % (fr[0], fr.max(), 0.5*fr.argmax(), fr[-1], LG[n]['steps'][-1]['var_rel']))

# ---- c  numbers stored against front length, tensor train and wavelets
fig = panel(W3, H); ax = fig.add_subplot(); wr = []
for n in NS:
    S = st(n); fr = np.array([s['front_cells'] for s in S]); y = np.array([s['storage']['0.03']['tt_svd'] for s in S]); w = np.array([min(s['storage']['0.03'][k] for k in ('wavelet_haar', 'wavelet_db2', 'wavelet_db4')) for s in S]); wr += list(w/fr)
    ax.plot(fr, y, marker=MK[n], color=SH[n], ms=3.0, ls='none', zorder=4); ax.plot(fr, w, marker=MK[n], color=WV, ms=2.6, ls='none', zorder=3, alpha=0.85, mec='white', mew=0.25)
xs = np.array([400, 2e5]); ax.plot(xs, np.median(rat)*xs, color=PAL['slate_lt'], lw=0.8, zorder=1); ax.plot(xs, np.median(wr)*xs, color=PAL['slate_lt'], lw=0.8, zorder=1, ls='--')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(400, 2.2e5); ax.set_ylim(300, 3e6); ax.minorticks_off(); grid(ax, 'both'); ax.set_xlabel('Front length (cells)'); ax.set_ylabel('Numbers stored')
h = [Line2D([], [], marker='o', color=TT, ls='none', ms=3.4), Line2D([], [], marker='o', color=WV, ls='none', ms=3.2)]; ax.legend(h, ['Tensor train', 'Wavelets'], loc='upper left', **LEG)
note(ax, 0.96, 0.06, f'{np.median(rat):.1f} and {np.median(wr):.1f}\nper cell of front', tone='teal', ha='right', va='bottom'); ax.set_title('Size follows the front'); savepanel(fig, 'hold_c_front'); wr = np.array(wr)
print('wavelet numbers per front cell: min %.2f max %.2f median %.2f' % (wr.min(), wr.max(), np.median(wr)))

# ---- e  control: difference from the grid after eight turnover times for the standard form and for the least-squares form with 1, 1.5, 2 and 3 rows per column
CMPF = J('stab/mix_compare.json'); have_e = False
if CMPF:
    cases = [(1024, 32), (1024, 64), (1024, 96), (1024, 128), (2048, 48), (2048, 64), (2048, 96), (2048, 128), (4096, 64), (4096, 96), (4096, 128)]; cols = [('sq', 'Standard'), ('o1.0', '1'), ('o1.5', '1.5'), ('o2.0', '2')]
    def val(N, c, k):
        r = CMPF.get(f'st_N{N}_c{c}_{k}|lag_dense_N{N}', {}).get('16'); return None if r is None else (100*r['rel_l2'] if np.isfinite(r['rel_l2']) else np.inf)
    M = np.array([[np.nan if val(N, c, k) is None else val(N, c, k) for k, _ in cols] for N, c in cases]); have_e = np.isfinite(M).sum() > 30
if have_e:
    Wm, Hm = 79.0, 32.6; fig = panel(Wm, Hm, layout=None); ax = axmm(fig, 13.0, 0.6, Wm - 13.6, Hm - 8.6); nr, nc = M.shape
    for i in range(nr):
        for j in range(nc):
            v = M[i, j]
            if np.isnan(v): ax.add_patch(Rectangle((j, nr - 1 - i), 1, 1, fc=PAL['slate_bg'], ec='white', lw=0.6)); continue
            bad = (not np.isfinite(v)) or v > 100; col = '#5E1F0C' if bad else mpl.colors.to_hex(CM_ERR(min(1.0, 0.12 + 0.55*np.log10(max(v, 0.3)/0.3)/np.log10(100/0.3))))
            ax.add_patch(Rectangle((j, nr - 1 - i), 1, 1, fc=col, ec='white', lw=0.6)); ax.text(j + 0.5, nr - 0.5 - i, 'diverges' if bad else (f'{v:.1f}' if v < 10 else f'{v:.0f}'), ha='center', va='center', fontsize=5.3, color='white' if bad or v > 8 else INK, fontweight='bold' if bad else 'normal')
    ax.set_xlim(0, nc); ax.set_ylim(0, nr); ax.axis('off')
    for j, lab in enumerate(['Standard', '1 row', '1.5 rows', '2 rows']): ax.text(j + 0.5, nr + 0.2, lab, ha='center', va='bottom', fontsize=5.6)
    ax.text(2.5, nr + 1.25, 'Least squares, rows per column', ha='center', va='bottom', fontsize=5.6); ax.plot([1.05, 3.95], [nr + 1.15]*2, color=PAL['axis'], lw=0.5, clip_on=False)
    for i, (N, c) in enumerate(cases): ax.text(-0.04, nr - 0.5 - i, f'{c}', ha='right', va='center', fontsize=5.5)
    for N in (1024, 2048, 4096):
        ii = [i for i, (n_, _) in enumerate(cases) if n_ == N]; ax.text(-0.42, nr - 0.5 - np.mean(ii), f'{N:,}²', ha='center', va='center', fontsize=5.5, rotation=90, color=PAL['muted'])
    ax.text(-0.04, nr + 0.2, 'Bond', ha='right', va='bottom', fontsize=5.5, color=PAL['muted'])
    fig.text(0.56, (Hm - 1.7)/Hm, 'Difference from grid (%)', ha='center', va='center', fontsize=6.5, fontweight='bold'); savepanel(fig, 'hold_e_control')
    div = {lab: int((np.isinf(M[:, j]) | (np.nan_to_num(M[:, j], nan=0.0) > 100)).sum()) for j, (_, lab) in enumerate(cols)}; print('diverged of 11:', div)

# ---- extra panels for Extended Data Fig. 10: variance of the dye and the ratio of tensor-train to wavelet numbers through the mixing time
W4 = (174 - 3*3.4)/4; H4 = 45.0
fig = panel(W4, H4); ax = fig.add_subplot()
for n in NS: ax.plot([s['t'] for s in LG[n]['steps']], [s['var_rel'] for s in LG[n]['steps']], color=SH[n], label=f'{n:,}²')
ax.set_xlim(0, 40); ax.set_ylim(0, 1.05); ax.set_xticks([0, 10, 20, 30, 40]); grid(ax); ax.set_xlabel('Time (turnover times)'); ax.set_ylabel('Variance of the dye (relative)'); ax.legend(loc='lower left', **LEG); ax.set_title('Mixing'); savepanel(fig, 'hold_x_var')
fig = panel(W4, H4); ax = fig.add_subplot()
for n in NS:
    S = st(n); ax.plot([s['t'] for s in S], [s['storage']['0.03']['tt_svd']/min(s['storage']['0.03'][k] for k in ('wavelet_haar', 'wavelet_db2', 'wavelet_db4')) for s in S], color=SH[n], marker=MK[n], ms=2.6, label=f'{n:,}²')
ax.set_xlim(-1, 41); ax.set_ylim(0, 16); ax.set_xticks([0, 10, 20, 30, 40]); grid(ax); ax.set_xlabel('Time (turnover times)'); ax.set_ylabel('Tensor train / wavelet numbers'); ax.legend(loc='lower left', ncol=2, columnspacing=0.8, **LEG); ax.set_title('Against wavelets'); savepanel(fig, 'hold_y_ratio')

B = Brick('fig_hold'); B.row([('a', 'f1_d_train'), ('b', 'hold_b_mix'), ('c', 'hold_c_front')], gutter=3.6, gap=3.0)
B.row([('d', 'f3_g_time'), ('e', 'phase_e_resol'), ('f', 'phase_f_storage'), ('g', 'phase_g_cost')], gutter=3.4); B.render()          # fields, control of the cross forms and convergence: Extended Data Fig. 6 (fig_ed_v3.py)
