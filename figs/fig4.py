"""Fig. 4. Four-dimensional phase space: the two-stream instability of a plasma (Vlasov-Poisson, two space and two velocity dimensions).
Panels are exported one by one to figs/panels/ and assembled into a flush 180 mm brick (see brick.py)."""
from style import *
from brick import Brick
P = os.path.join(R, 'plasma'); Jp = lambda n: J('plasma/' + n); INK = PAL['ink']
def sl(tag, s):
    f = os.path.join(P, f'{tag}_s{s}_xvx.npy'); return np.load(f) if os.path.exists(f) else None
dn = Jp('vlasov_dense_N64.json'); dn128 = Jp('vlasov_dense_N128.json')
runs = [('vlasov_os_N64_c64_e1e-3.json', 64, bondc(64), ':', 'v'), ('vlasov_os_N64_c96_e3e-4.json', 96, bondc(96), '--', 's'), ('vlasov_os_N64_c128_e1e-4.json', 128, bondc(128), '-', 'o')]
lad = [(n, f'vlasov_os_N{n}_c96_e3e-4.json') for n in (64, 128, 256, 1024)]; full = lambda f: Jp(f) and len(Jp(f)['steps']) > 120
pw = lambda n, D=4: f'${n:,}^{D}$'.replace(',', '{,}')

# ---------------- a  slices of phase space: the grid solution over time, the tensor train at the finest finished resolution, and its difference from the grid at 128^4
big = next(((t, n) for t, n in (('os_N1024_c96_e3e-4', 1024), ('os_N256_c96_e3e-4', 256), ('os_N128_c96_e3e-4', 128)) if sl(t, 120) is not None), None)
g6 = 2.6; x0 = 5.0; GAP = 7.6; S = (174.0 - x0 - 5*g6 - GAP)/6; Ha = S + 9.4; fig = panel(174.0, Ha, layout=None); vmax = float(sl('dense_N64', 0).max()); xs = [x0 + i*(S + g6) + (GAP if i >= 4 else 0.0) for i in range(6)]; EXT = (0, 10*np.pi, -7, 7); axs = []
def tile(i, im, ttl, cmap=CM_PLASMA, vmin=0, vmax_=None):
    ax = axmm(fig, xs[i], 5.4, S, S, frame=True); ax.imshow(im.T, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax if vmax_ is None else vmax_, interpolation='nearest', aspect='auto', extent=EXT); ax.set_title(ttl, pad=2.6)
    ax.set_xticks([0, 10*np.pi]); tl = ax.set_xticklabels(['0', '10π'], fontsize=5.6); tl[0].set_ha('left'); tl[1].set_ha('right'); ax.tick_params(length=1.6, pad=1.2); ax.set_xlabel('Position', labelpad=-4.5, fontsize=5.8)
    if i == 0: ax.set_yticks([-7, 0, 7]); ax.set_yticklabels(['−7', '0', '7'], fontsize=5.6); ax.set_ylabel('Velocity', labelpad=0.5, fontsize=5.8)
    return ax
for i, (s, ttl) in enumerate([(0, 'Time 0'), (40, 'Time 8'), (80, 'Time 16'), (120, 'Time 24')]): axs.append(tile(i, sl('dense_N64', s), ttl))
note(axs[0], 0.04, 0.045, f"grid, {pwb(64)}", tone='slate', va='bottom', size=5.8)
tag, n = big; d = Jp(f'vlasov_{tag}.json'); ax = tile(4, sl(tag, 120), 'Time 24, tensor train'); note(ax, 0.04, 0.045, f"{pwb(n)} points\n{max(s_['params'] for s_ in d['steps']):,} numbers", tone='teal', va='bottom', size=5.8)
df = sl('os_N128_c96_e3e-4', 120) - sl('dense_N128', 120); m = float(np.abs(df).max()); ax = tile(5, df, 'Tensor train minus grid', cmap=CM_VORT, vmin=-m, vmax_=m); note(ax, 0.04, 0.045, f"{pwb(128)} points\nup to {100*m/float(sl('dense_N128', 120).max()):.0f}% of the peak", tone='slate', va='bottom', size=5.8)
cbar(fig, xs[3] + S + 0.9, 5.4, 1.2, S, CM_PLASMA, 0, vmax, ticks=[0, vmax], ticklabels=['0', f'{vmax:.2f}'], label='Distribution')
savepanel(fig, 'f4_a_slices')

# ---------------- b  electric energy: growth and saturation of the instability
W4 = (174 - 3*3.4)/4; H = 45.0; fig = panel(W4, H); ax = fig.add_subplot(); ax.semilogy([s['t'] for s in dn['steps']], [s['electric_energy'] for s in dn['steps']], color=C['grid'], lw=2.0, label='Grid', solid_capstyle='round')
for f, chi, col, ls, mk in runs:
    d = Jp(f)
    if d: ax.semilogy([s['t'] for s in d['steps']], [s['electric_energy'] for s in d['steps']], color=col, ls=ls, lw=0.9, label=f'Bond {chi}')
ax.set_xlabel(TIME_P); ax.set_ylabel('Electric energy (dimensionless)'); ax.set_xlim(0, 24); ax.set_ylim(0.05, 300); ax.set_xticks([0, 8, 16, 24]); grid(ax); ax.legend(loc='lower right', fontsize=5.5); ax.set_title('Instability on 64 points per side')
savepanel(fig, 'f4_b_energy')

# ---------------- c  difference from the grid solution, three bond dimensions and the best possible truncation
fig = panel(W4, H); ax = fig.add_subplot()
for f, chi, col, ls, mk in runs:
    d = Jp(f)
    if d:
        e = np.array([(s['t'], 100*s['err_vs_dense'], 100*s['best_rank_err']) for s in d['steps'] if 'err_vs_dense' in s]); ax.semilogy(e[:, 0], e[:, 1], marker=mk, color=col, ls=ls, label=f'Bond {chi}')
        if chi == 128: ax.semilogy(e[:, 0], e[:, 2], color=PAL['slate'], ls=(0, (1, 1.5)), lw=1.0, label='Best possible, 128')
ax.set_xlabel(TIME_P); ax.set_ylabel('Difference from grid (%)'); ax.set_xlim(0, 25); ax.set_ylim(0.003, 900); ax.set_xticks([0, 8, 16, 24]); plain_log(ax, 'y', [0.01, 0.1, 1, 10, 100], ['0.01', '0.1', '1', '10', '100']); grid(ax)
ax.legend(loc='upper left', fontsize=5.5, ncol=2, labelspacing=0.12, borderaxespad=0.0, columnspacing=0.8, handlelength=1.5); ax.set_title('Accuracy over time')
savepanel(fig, 'f4_c_error')

# ---------------- d  the bond dimension that the grid solution itself needs, as filaments form
fig = panel(W4, H); ax = fig.add_subplot()
for d, n, col in ((dn, 64, PAL['slate_lt']), (dn128, 128, PAL['ink'])):
    if d:
        q = np.array([(s['t'], s['need_chi_0.01'], s['need_chi_0.03']) for s in d['steps'] if 'need_chi_0.01' in s]); ax.plot(q[:, 0], q[:, 1], 'o-', color=col, label=f'{pw(n)}, 1% error'); ax.plot(q[:, 0], q[:, 2], 's--', color=col, label=f'{pw(n)}, 3% error')
ax.set_xlabel(TIME_P); ax.set_ylabel('Bond dimension needed'); ax.set_xlim(-1, 25); ax.set_ylim(0, 150); ax.set_xticks([0, 8, 16, 24]); grid(ax); ax.legend(loc='upper left', fontsize=5.6, labelspacing=0.12, borderaxespad=0.0); ax.set_title('What the grid solution needs')
savepanel(fig, 'f4_d_need')

# ---------------- e  bond dimension along the chain at four times, in the finest finished run
fig = panel(W4, H); ax = fig.add_subplot(); tag, n = big; d = Jp(f'vlasov_{tag}.json'); cap = max(s_['chi'] for s_ in d['steps'])
for s_, ls_, mk_ in zip((0, 40, 80, 120), (':', '-.', '--', '-'), ('v', 's', 'D', 'o')): b_ = d['steps'][s_]['bonds']; ax.plot(np.arange(1, len(b_) + 1), b_, marker=mk_, ls=ls_, color=C['tt'], label=f"Time {d['steps'][s_]['t']:.0f}")
ax.axhline(cap, color=PAL['red'], lw=0.72, ls='--'); ax.text(len(b_) + 0.2, cap + 3, f'cap, {cap}', fontsize=5.5, fontweight='bold', color=PAL['red'], ha='right', va='bottom')
ax.set_xlabel('Scale, coarse to fine'); ax.set_ylabel('Bond dimension'); ax.set_ylim(0, cap*1.6); ax.set_xticks(range(1, len(b_) + 1)); grid(ax); ax.legend(loc='upper left', ncol=2, fontsize=5.5, labelspacing=0.12, columnspacing=0.9, borderaxespad=0.0); ax.set_title('Fine scales fill up')
savepanel(fig, 'f4_e_bond')

# ---------------- f numbers stored, g peak memory, h time per step, against resolution
W3 = (174 - 2*3.6)/3; H3 = 44.0; Ns = np.array([64, 128, 256, 512, 1024]); med = lambda d: float(np.mean(d['sec'][1:])); pk = lambda d: float(np.max(d['peak_GB']))
tt = [(n, Jp(f)) for n, f in lad if full(f)]; part = []; gd = [(n, Jp(f'vlasov_dense_N{n}.json')) for n in (64, 128) if Jp(f'vlasov_dense_N{n}.json')]
def xres(ax): ax.set_xscale('log', base=2); plain_log(ax, 'x', [64, 128, 256, 512, 1024], ['64', '128', '256', '512', '1,024']); ax.set_xlim(52, 1300); ax.set_xlabel('Points per dimension'); grid(ax)
fig = panel(W3, H3); ax = fig.add_subplot()
for (n, d), ls_, mk in zip(tt, (':', '-.', '--', '-'), ('v', 's', 'D', 'o')):
    t_ = [s['t'] for s in d['steps']]; y_ = [float(n)**4/s['params'] for s in d['steps']]; ax.semilogy(t_, y_, color=C['tt'], ls=ls_, marker=mk, markevery=20); ax.text(24.6, y_[-1], pw(n), fontsize=5.8, color=C['tt'], ha='left', va='center')
ax.set_xlabel(TIME_P); ax.set_ylabel('Grid points per number stored'); ax.set_xlim(0, 28.5); ax.set_xticks([0, 8, 16, 24]); ax.set_ylim(10, 1e8); ax.set_yticks([1e2, 1e4, 1e6, 1e8]); ax.minorticks_off(); grid(ax); ax.set_title('Compression over time, bond 96')
savepanel(fig, 'f4_f_storage')
fig = panel(W3, H3); ax = fig.add_subplot(); g = [(n, pk(d)) for n, d in gd]; ax.loglog(*zip(*g), 'o-', color=C['grid'], zorder=5, label='Grid'); xe = np.array([128, 1024.]); ax.loglog(xe, g[-1][1]*(xe/128)**4, color=C['grid'], ls=(0, (1, 1.5)), lw=0.9); ax.plot([256, 1024], [g[-1][1]*16, g[-1][1]*4096], 'o', mfc='white', mec=C['grid'], mew=0.8, ls='none', label='Grid, extrapolated')
ax.loglog([n for n, _ in tt], [pk(d) for n, d in tt], 's-', color=bondc(96), ms=2.8, zorder=2, label='Tensor train, bond 96')
if part: ax.loglog([n for n, _ in part], [pk(d) for n, d in part], 's', mfc='white', mec=C['tt'], mew=0.8, ls='none')
ax.axhline(24, color=PAL['red'], lw=0.72, ls='--'); ax.text(1250, 30, 'card limit, 24 GB', fontsize=5.4, fontweight='bold', color=PAL['red'], va='bottom', ha='right')
xres(ax); ax.set_ylabel('Peak memory (GB)'); ax.set_ylim(0.1, 1e6); ax.set_yticks([0.1, 1, 10, 100, 1e3, 1e4, 1e5]); ax.set_yticklabels(['0.1', '1', '10', '100', '1,000', '10,000', '100,000']); ax.minorticks_off(); plain_log(ax, 'x', [64, 128, 256, 512, 1024], ['64', '128', '256', '512', '1,024']); ax.legend(loc='upper left', fontsize=5.5); ax.set_title('Memory on the card')
savepanel(fig, 'f4_g_memory')
fig = panel(W3, H3); ax = fig.add_subplot(); g = [(n, med(d)) for n, d in gd]; ax.loglog(*zip(*g), 'o-', color=C['grid'], zorder=5, label='Grid'); ax.loglog(xe, g[-1][1]*(xe/128)**4, color=C['grid'], ls=(0, (1, 1.5)), lw=0.9); ax.plot([256, 1024], [g[-1][1]*16, g[-1][1]*4096], 'o', mfc='white', mec=C['grid'], mew=0.8, ls='none', label='Grid, extrapolated')
ax.loglog([n for n, _ in tt], [med(d) for n, d in tt], 's-', color=bondc(96), ms=2.8, zorder=2, label='Tensor train, bond 96')
if part: ax.loglog([n for n, _ in part], [med(d) for n, d in part], 's', mfc='white', mec=C['tt'], mew=0.8, ls='none')
xres(ax); ax.set_ylabel('Time per step (s)'); ax.set_ylim(0.05, 1e6); ax.set_yticks([0.1, 1, 10, 100, 1e3, 1e4, 1e5]); ax.set_yticklabels(['0.1', '1', '10', '100', '1,000', '10,000', '100,000']); ax.minorticks_off(); plain_log(ax, 'x', [64, 128, 256, 512, 1024], ['64', '128', '256', '512', '1,024']); ax.legend(loc='upper left', fontsize=5.5); ax.set_title('Time per step')
savepanel(fig, 'f4_h_time')

B = Brick('fig4'); B.row([('a', 'f4_a_slices')], gap=3.0); B.row([('b', 'f4_b_energy'), ('c', 'f4_c_error'), ('d', 'f4_d_need'), ('e', 'f4_e_bond')], gutter=3.4, gap=3.0)
B.row([('f', 'f4_f_storage'), ('g', 'f4_g_memory'), ('h', 'f4_h_time')], gutter=3.6); B.render()
