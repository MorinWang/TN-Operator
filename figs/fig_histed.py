"""Extended Data Fig. 4 of the paper: field histories in phase space, details.
a  the distribution in a window at time 50: state of the Fourier grid on 128^4 points and the reading along its own history;
b  low-rank solver on 64^4 points, state and history against the rank;  c  the same in six dimensions on 32^6 points;
d  Fourier grids and tensor trains, state and history;  e  modes of the history that are read;  f  median distance between
the feet of the characteristics of two histories against time.
Data: results/replay (knd_replay.py, replay_analyze.py), results/knd_h/slices."""
import numpy as np, os, glob, json
from style import *
from brick import Brick
for f_ in glob.glob(os.path.join(PANELS, 'histed_*.pdf')): os.remove(f_)
RP = os.path.join(R, 'replay'); SL = os.path.join(R, 'knd_h', 'slices'); S = J('replay/summary.json'); RUN = S['runs']; INK, LR, TTc = C['grid'], PAL['purple'], C['tt']
LEG = dict(fontsize=5.4, handlelength=1.9, labelspacing=0.16, borderaxespad=0.1); Lx, vmax = 10*np.pi, 7.0; W4 = (174 - 3*3.4)/4; H = 44.0
T4 = {40: dict(color=PAL['slate']), 50: dict(color=INK)}

# ---- a  a window of the plane at time 50: what a grid of 128 points per dimension holds and what its field history carries
st = np.load(f'{SL}/ts_obl_d2_spec_N128_dt05_s1000_xv.npy').astype(float); zm = np.load(f'{RP}/pic_d2_N128_zoom_t50_xv.npy').astype(float); x0, x1, v0, v1 = 11.0, 20.4, -1.6, 1.6
i0, i1 = int(round(x0/Lx*128)), int(round(x1/Lx*128)); j0, j1 = int(round((v0 + vmax)/(2*vmax)*128)), int(round((v1 + vmax)/(2*vmax)*128)); own = st[i0:i1, j0:j1]
g = 2.4; Wt = (2*W4 + 3.4 - g)/2; Ht = H - 4.4; fig = panel(2*W4 + 3.4, Ht + 4.4, layout=None); vm = float(zm.max())
for i, (a, t_) in enumerate(((own, 'State of the grid, $128^4$ points'), (zm, 'Read along its field history'))):
    ax = axmm(fig, i*(Wt + g), 0, Wt, Ht, frame=True); ax.imshow(a.T, origin='lower', cmap=CM_PLASMA, vmin=0, vmax=vm, aspect='auto', interpolation='nearest' if i == 0 else 'bilinear'); ax.set_title(t_, pad=2.6)
savepanel(fig, 'histed_a_zoom')

# ---- b, c  low-rank solver: difference from the reference against the rank, state (open) and field history (filled)
def ranks(name, fmt, rk, title):
    fig = panel(W4, H); ax = fig.add_subplot()
    for t, stl in T4.items():
        q = [(r, RUN[fmt.format(r)].get(str(t))) for r in rk if fmt.format(r) in RUN]; q = [(r, v) for r, v in q if v and 'own' in v]
        if not q: continue
        ax.plot([r for r, _ in q], [100*max(v['rep_n'], 1e-5) for _, v in q], marker='o', label=f'Time {t}', **stl); ax.plot([r for r, _ in q], [100*v['own'] for _, v in q], marker='o', ls=(0, (2.2, 1.4)), mfc='white', mec=stl['color'], mew=0.8, **stl)
    ax.set_xscale('log', base=2); ax.set_yscale('log'); plain_log(ax, 'x', rk, [str(r) for r in rk]); plain_log(ax, 'y', [0.01, 0.1, 1, 10, 100], ['0.01', '0.1', '1', '10', '100']); ax.set_ylim(0.01, 150); grid(ax)
    ax.set_xlabel('Rank'); ax.set_ylabel('Difference from reference (%)'); l1 = ax.legend(loc='lower left', **LEG); ax.add_artist(l1)
    ax.legend([Line2D([], [], color=PAL['axis'], marker='o', lw=1.0, ms=3), Line2D([], [], color=PAL['axis'], marker='o', lw=1.0, ms=3, mfc='white', ls=(0, (2.2, 1.4)))], ['Field history', 'State'], loc='upper right', **LEG); ax.set_title(title); savepanel(fig, name)
ranks('histed_b_rank4', 'ts_obl_d2_dlra_N64_r{}_n4', [8, 16, 32, 64, 128], 'Low rank, $64^4$ points')
ranks('histed_c_rank6', 'ts_obl_d3_dlra_N32_r{}_n4', [16, 32, 64], 'Low rank, $32^6$ points')

# ---- d, e  grids and tensor trains at times 40 and 50: state and history (bars)
from matplotlib.patches import Patch
def bars(name, t):
    fig = panel(W4, H); ax = fig.add_subplot(); items = [('ts_obl_d2_spec_N32_dt05', 'Grid\n32', INK), ('ts_obl_d2_spec_N64_dt05', 'Grid\n64', INK), ('ts_obl_d2_spec_N128_dt05', 'Grid\n128', INK), ('ts_obl_d2_pairs_N128_r64', 'Train\nlinear', TTc), ('ts_obl_d2_pairs_N128_r128_cubic', 'Train\ncubic', TTc)]
    items = [it for it in items if it[0] in RUN and str(t) in RUN[it[0]]]; w = 0.36
    for i, (tag, lab, col) in enumerate(items):
        q = RUN[tag][str(t)]; ax.bar(i - w/2, 100*q['own'], w, color=col, alpha=0.38, edgecolor='white', linewidth=0.4, zorder=3)
        if q.get('rep_n', 0) > 1e-9: ax.bar(i + w/2, 100*q['rep_n'], w, color=col, edgecolor='white', linewidth=0.4, zorder=3)
    ax.set_yscale('log'); ax.set_ylim(0.03, 100); plain_log(ax, 'y', [0.1, 1, 10, 100], ['0.1', '1', '10', '100']); ax.set_xticks(range(len(items))); ax.set_xticklabels([it[1] for it in items], fontsize=5.4); grid(ax); ax.tick_params(axis='x', length=0)
    ax.set_ylabel('Difference from reference (%)'); ax.legend(handles=[Patch(color=PAL['slate'], alpha=0.38, label='State'), Patch(color=PAL['slate'], label='Field history')], loc='upper left', fontsize=5.4, handlelength=1.0, borderaxespad=0.1); ax.set_title(f'Four dimensions, time {t}'); savepanel(fig, name)
bars('histed_d_bars40', 40); bars('histed_e_bars50', 50)

# ---- f  modes of the history that are read
MSUM = J('replay/modes_summary.json'); fig = panel(W4, H); ax = fig.add_subplot()
for t, col in ((30, PAL['slate_lt']), (40, PAL['slate']), (50, INK)): ax.plot([1, 2, 3, 4], [100*MSUM[f'mm_d2_N128_m{m}'][str(t)] for m in (1, 2, 3, 4)], marker='o', color=col, label=f'Time {t}')
ax.set_yscale('log'); plain_log(ax, 'y', [0.01, 0.1, 1, 10], ['0.01', '0.1', '1', '10']); ax.set_xticks([1, 2, 3, 4]); ax.set_xlim(0.7, 4.3); grid(ax); ax.set_xlabel('Largest mode index read'); ax.set_ylabel('Difference from full reading (%)'); ax.legend(loc='lower left', **LEG)
ax.set_title('Modes of the history'); savepanel(fig, 'histed_f_modes')

# ---- g  median distance between the feet of two histories against time
fig = panel(W4, H); ax = fig.add_subplot()
for tag, lab, col, ls in (('ts_obl_d2_spec_N64_dt05', 'Grid, 64', INK, '-'), ('ts_obl_d2_spec_N32_dt05', 'Grid, 32', INK, '--'), ('ts_obl_d2_dlra_N64_r64_n4', 'Low rank, 64', '#4B2C4D', '-'), ('ts_obl_d2_dlra_N64_r32_n4', 'Low rank, 32', LR, '-'), ('ts_obl_d2_dlra_N64_r16_n4', 'Low rank, 16', '#C9B1CA', '-'), ('ts_obl_d2_pairs_N128_r64', 'Train, linear', TTc, ':')):
    d_ = J(f'replay/dq_{tag}.json')
    if d_: ax.plot([r['t'] for r in d_['res']], [r['d_med'] for r in d_['res']], color=col, ls=ls, marker='o', ms=2.8, label=lab)
ax.set_yscale('log'); ax.set_xticks((20, 30, 40, 50)); grid(ax); ax.set_xlabel(TIME_P); ax.set_ylabel('Median distance of the feet'); ax.set_ylim(bottom=ax.get_ylim()[0]*1e-3); ax.legend(loc='lower right', ncol=2, columnspacing=0.7, **{**LEG, 'fontsize': 5.0}); ax.set_title('Distance from the reference history'); savepanel(fig, 'histed_g_dist')

# ---- h  the law in phase space: difference between the distributions read along two histories against the displacement of the feet in velocity
import math
fig = panel(W4, H); ax = fig.add_subplot(); kv0 = 1/math.sqrt(2); xs_ = np.array([1e-6, 3]); ax.plot(xs_, xs_, color=PAL['slate_lt'], lw=0.8, zorder=1)
for f_ in sorted(glob.glob(os.path.join(RP, 'dq_*.json'))):
    tag = os.path.basename(f_)[3:-5]; col = INK if 'spec' in tag else (LR if 'dlra' in tag else TTc)
    for r in json.load(open(f_))['res']:
        if r['t'] >= 30 and r['dv'] > 0: ax.plot([r['dv']*kv0], [r['diff']], marker='s' if '_d3_' in tag else 'o', color=col, ms=3.8, ls='none', zorder=4, mec='white', mew=0.35)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(5e-6, 3); ax.set_ylim(5e-6, 3); ax.minorticks_off(); grid(ax, 'both'); ax.set_xticks([1e-5, 1e-3, 1e-1]); ax.set_yticks([1e-5, 1e-3, 1e-1])
ax.set_xlabel('Foot displacement $\\times$ gradient, $\\delta_v k_v$'); ax.set_ylabel('Difference of the distributions'); ax.set_title('The same rule in phase space')
ax.legend([Line2D([], [], marker='o', color=c_, ls='none', ms=4) for c_ in (INK, LR, TTc)], ['Grid, Fourier', 'Low rank', 'Tensor train'], loc='upper left', **LEG); savepanel(fig, 'histed_h_law')


# ---- i  a check that needs no reference (one space and one velocity dimension): the field of the density of the read distribution against the stored field,
#         and the difference of the reading from the resolved solution
S1 = J('replay/summary_1d.json'); NCOL = {32: '#B9C4CF', 64: '#7E8FA1', 128: '#465A70', 256: '#16202B'}; fig = panel(W4, H); ax = fig.add_subplot(); ax.plot([1e-5, 1], [1e-5, 1], color=PAL['slate_lt'], lw=0.8, zorder=1); chk = []
for N in (32, 64, 128, 256):
    dn = J(f'replay/dn_ts70_d1_N{N}.json'); base = {r['t']: r['field_diff'] for r in J(f"replay/dn_ts70_d1_N{S1['truth']}.json")['res']}
    for r in (dn['res'] if dn else []):
        t = int(r['t']); rd = S1['runs'][str(N)][str(t)]['read']; ax.plot([r['field_diff']], [rd], marker={30: 'o', 40: 's', 50: '^', 60: 'D'}[t], color=NCOL[N], ms=4.0, ls='none', zorder=4, mec='white', mew=0.3); chk.append((N, t, r['field_diff'], rd, base[r['t']]))
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(8e-6, 1); ax.set_ylim(8e-6, 1); ax.minorticks_off(); grid(ax, 'both'); ax.set_xticks([1e-5, 1e-3, 1e-1]); ax.set_yticks([1e-5, 1e-3, 1e-1]); ax.set_xlabel('Mismatch of the field'); ax.set_ylabel('Reading, difference from the solution')
l1 = ax.legend([Line2D([], [], marker='o', color=NCOL[n], ls='none', ms=4) for n in NCOL], [str(n) for n in NCOL], title='Grid side', title_fontsize=5.4, loc='upper left', **LEG); ax.add_artist(l1)
ax.legend([Line2D([], [], marker=m_, color=PAL['axis'], ls='none', ms=3.6) for m_ in ('o', 's', '^', 'D')], ['30', '40', '50', '60'], title='Time', title_fontsize=5.4, loc='lower right', **LEG); ax.set_title('A check without a reference'); savepanel(fig, 'histed_i_check')
print('check: reading error / field mismatch', ' '.join(f'N{N} t{t}: {rd/fd:.1f}' for N, t, fd, rd, b in chk if fd > 3*b))

# ---- j  the grid whose state is as accurate as the field history of a coarser grid (one space and one velocity dimension)
r1 = {int(N): {int(t): v for t, v in r.items()} for N, r in S1['runs'].items()}; NS = [32, 64, 128, 256]
def neq(N, t):
    y = r1[N][t]['read']; e = [r1[M][t]['own'] for M in NS]
    if y <= e[-1] or y > e[0]: return None
    for (Na, ea), (Nb, eb) in zip(zip(NS[:-1], e[:-1]), zip(NS[1:], e[1:])):
        if eb < y <= ea: return Na*(Nb/Na)**(math.log(ea/y)/math.log(ea/eb))
fig = panel(W4, H); ax = fig.add_subplot(); ax.axhline(1, color=PAL['slate_lt'], lw=0.8, zorder=1); ax.axvspan(35.5, 35.5 + 17.1, color=PAL['slate_xlt'], alpha=0.35, lw=0, zorder=0)
for N in (32, 64, 128):
    pts = [(t, neq(N, t)/N) for t in sorted(r1[N]) if neq(N, t)]; ax.plot([p[0] for p in pts], [p[1] for p in pts], color=NCOL[N], marker='o', ms=2.8, label=str(N), zorder=4)
ax.set_yscale('log', base=2); plain_log(ax, 'y', [1, 2, 4, 8], ['1', '2', '4', '8']); ax.set_ylim(0.8, 9); ax.set_xlim(29, 71); ax.set_xticks(range(30, 71, 10)); grid(ax); ax.set_xlabel(TIME_P); ax.set_ylabel('Equivalent grid / grid of the history')
ax.legend(title='Grid side', title_fontsize=5.4, loc='upper right', **LEG); ax.set_title('What a history is worth'); savepanel(fig, 'histed_j_equiv')

# ---- k  bounds on the reference in four dimensions: the two finest histories against each other, field modes up to 16 against 8,
#         and for comparison the history of the grid on 128 points against the resolved solution in one dimension
STm = J('replay/summary_time.json'); bd = (STm or {}).get('bound', {})
if bd.get('N128_vs_N256') or bd.get('K16_vs_K8'):
    fig = panel(W4, H); ax = fig.add_subplot(); ax.axvspan(35.5, 35.5 + 17.1, color=PAL['slate_xlt'], alpha=0.35, lw=0, zorder=0)
    r_ = S1['runs']['128']; t_ = sorted(int(x) for x in r_); ax.plot(t_, [100*max(r_[str(x)]['read'], 1e-6) for x in t_], color=PAL['slate'], lw=0.9, ls=(0, (2.2, 1.4)), label='1D, 128 against the solution', zorder=3)
    for key, lab, col, mk in (('N128_vs_N256', '$128^4$ against $256^4$', INK, 'o'), ('K16_vs_K8', 'Field modes to 16 against 8', LR, 's')):
        b_ = bd.get(key) or {}
        if b_: tt_ = sorted(int(x) for x in b_); ax.plot(tt_, [100*max(b_[str(x)], 1e-6) for x in tt_], color=col, marker=mk, ms=2.8, lw=1.0, label=lab, zorder=4)
    ax.set_yscale('log'); ax.set_ylim(0.0008, 300); plain_log(ax, 'y', [0.001, 0.01, 0.1, 1, 10, 100], ['0.001', '0.01', '0.1', '1', '10', '100']); ax.set_xlim(29, 71); ax.set_xticks(range(30, 71, 10)); grid(ax); ax.set_xlabel(TIME_P); ax.set_ylabel('Difference between readings (%)')
    ax.legend(loc='upper left', **{**LEG, 'fontsize': 5.0}); ax.set_title('Bounds on the reference'); savepanel(fig, 'histed_k_ref')

B = Brick('fig_histed'); B.row([('a', 'histed_a_zoom'), ('b', 'histed_b_rank4'), ('c', 'histed_c_rank6')], gutter=3.4, gap=3.0)
B.row([('d', 'histed_d_bars40'), ('e', 'histed_e_bars50'), ('f', 'histed_f_modes'), ('g', 'histed_g_dist')], gutter=3.4, gap=3.0)
row3 = [('h', 'histed_h_law'), ('i', 'histed_i_check'), ('j', 'histed_j_equiv')] + ([('k', 'histed_k_ref')] if os.path.exists(os.path.join(PANELS, 'histed_k_ref.pdf')) else [])
B.row(row3, gutter=3.4); B.render()
