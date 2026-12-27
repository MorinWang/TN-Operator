"""Fig. 4 on paired sites. Four-dimensional phase space: the two-stream instability (Vlasov-Poisson, two space and two velocity dimensions),
runs ts_obl of code/knd_vlasov.py (amplitude 1e-3, 250 steps of 0.2). Tensor trains with one chain per coordinate pair (x_a, v_a);
fused sites (one site per scale, the layout of fig4.py) appear only as the dotted, open-marker comparison.
Reads results/knd/summary.json, results/knd/<run>.json, results/knd/rank_<run>.json and results/knd/slices/*.npy.
Panels are exported one by one to figs/panels/ and assembled into a flush 180 mm brick (see brick.py). Layout and helpers follow fig4.py.
Colours: grid ink, tensor trains teal; bondc(cap) only where several bond caps share a panel (b, c); open markers = extrapolated or fused;
theory-like bounds slate dotted; limits PAL['red'] dashed."""
from style import *
from brick import Brick
import glob
for f_ in glob.glob(os.path.join(PANELS, 'f4p_*.pdf')): os.remove(f_)          # never assemble a stale panel
K = os.path.join(R, 'knd'); S_ = J('knd/summary.json') or dict(runs={}); RUNS = S_['runs']; INK, TT, RED, SLATE = C['grid'], C['tt'], PAL['red'], PAL['slate']
run = lambda tag: J(f'knd/{tag}.json')
done = lambda t: (t in RUNS and RUNS[t]['finished']) or bool((run(t) or {}).get('finished'))      # spectral-grid runs are not in summary.json
def sl(tag, s):
    f = os.path.join(K, 'slices', f'{tag}_s{s}_xv.npy'); return np.load(f).astype(float) if os.path.exists(f) else None
pw = lambda n, D=4: f'${n:,}^{D}$'.replace(',', '{,}')
hollow = lambda col: dict(mfc='white', mec=col, mew=0.8)
LEG = dict(fontsize=5.5, handlelength=1.7, labelspacing=0.16, borderaxespad=0.1)
def key(ax, entries, **kw): return ax.legend(handles=[Line2D([], [], **p) for _, p in entries], labels=[l for l, _ in entries], **{**LEG, **kw})
G64, G128 = 'ts_obl_d2_dense_N64', 'ts_obl_d2_dense_N128'; LAD = [(n, f'ts_obl_d2_pairs_N{n}_r64') for n in (64, 128, 256, 512, 1024)]; BIG = 'ts_obl_d2_pairs_N1024_r64'
CAPS = [(16, 'v'), (32, 's'), (64, 'D'), (128, 'o')]; PAIR = lambda c: f'ts_obl_d2_pairs_N128_r{c}'; FUS = 'ts_obl_d2_fused_N128_r64'      # runs of panels b and c, all on 128^4
tser = lambda d, k: (np.array([s['t'] for s in d['steps']]), np.array([s[k] for s in d['steps']]))
errs = lambda d: np.array([(s['t'], 100*s['err_vs_dense']) for s in d['steps'] if 'err_vs_dense' in s])

# ---------------- a  slices of phase space: the grid solution at four times, the paired tensor train on 1,024^4 points, and train minus grid on 128^4
g6 = 2.6; x0 = 5.0; GAP = 9.6; S = (174.0 - x0 - 5*g6 - GAP)/6; Ha = S + 9.4; fig = panel(174.0, Ha, layout=None); xs = [x0 + i*(S + g6) + (GAP if i >= 4 else 0.0) for i in range(6)]
gj = run(G128); Lx = gj['Lx']; vmx = gj['args']['vmax']; dtg = gj['args']['dt']; EXT = (0, Lx, -vmx, vmx); vmax = float(sl(G128, 0).max()); LAST = 250; axs = []
def tile(i, im, ttl, cmap=CM_PLASMA, vmin=0, vmax_=None):
    ax = axmm(fig, xs[i], 5.4, S, S, frame=True); ax.imshow(im.T, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax if vmax_ is None else vmax_, interpolation='nearest', aspect='auto', extent=EXT); ax.set_title(ttl, pad=2.6)
    ax.set_xticks([0, Lx]); tl = ax.set_xticklabels(['0', '10π'], fontsize=5.6); tl[0].set_ha('left'); tl[1].set_ha('right'); ax.tick_params(length=1.6, pad=1.2); ax.set_xlabel('Position $x_1$', labelpad=-4.5, fontsize=5.8)
    if i == 0: ax.set_yticks([-vmx, 0, vmx]); ax.set_yticklabels([f'−{vmx:g}', '0', f'{vmx:g}'], fontsize=5.6); ax.set_ylabel('Velocity $v_1$', labelpad=0.5, fontsize=5.8)
    return ax
for i, s in enumerate((0, 150, 200, 250)): axs.append(tile(i, sl(G128, s), f'Time {s*dtg:.0f}'))
note(axs[0], 0.04, 0.045, f"grid, {pwb(128)}", tone='slate', va='bottom', size=5.8)
cbar(fig, xs[3] + S + 0.9, 5.4, 1.2, S, CM_PLASMA, 0, vmax, ticks=[0, vmax], ticklabels=['0', f'{vmax:.2f}'], label='Distribution')
if done(BIG):
    ax = tile(4, sl(BIG, LAST), f'Time {LAST*dtg:.0f}, tensor train'); note(ax, 0.04, 0.045, f"{pwb(1024)} points\n{RUNS[BIG]['params_max']:,} numbers", tone='teal', va='bottom', size=5.8)
t128 = PAIR(64)
if done(t128):
    df = sl(t128, LAST) - sl(G128, LAST); m = float(np.abs(df).max()); ax = tile(5, df, 'Tensor train minus grid', cmap=CM_VORT, vmin=-0.5*m, vmax_=0.5*m)      # colours saturate at half the largest difference
    note(ax, 0.04, 0.045, f"{pwb(128)} points\nup to {100*m/float(sl(G128, LAST).max()):.1f}% of the peak", tone='slate', va='bottom', size=5.8)
savepanel(fig, 'f4p_a_slices')

# ---------------- b  electric energy on 128^4: grid, paired trains at four bond caps, fused sites at cap 64
W4 = (174 - 3*3.4)/4; H = 45.0; fig = panel(W4, H); ax = fig.add_subplot(); t, e = tser(gj, 'ee'); ax.semilogy(t, e, color=INK, lw=2.0, solid_capstyle='round'); shown = []
for c, mk in CAPS:
    d = run(PAIR(c))
    if d and done(PAIR(c)): t, e = tser(d, 'ee'); ax.semilogy(t, e, color=bondc(c), lw=0.9, marker=mk, markevery=(15 + c % 7, 40)); shown.append((f'Bond {c}', dict(color=bondc(c), marker=mk, lw=0.9)))
d = run(FUS); other = [('Grid', dict(color=INK, lw=2.0))]
if d and done(FUS): t, e = tser(d, 'ee'); ax.semilogy(t, e, color=bondc(64), lw=0.9, ls=':', marker='D', markevery=(35, 40), **hollow(bondc(64))); other.append(('Bond 64, fused', dict(color=bondc(64), ls=':', marker='D', lw=0.9, **hollow(bondc(64)))))
ax.set_xlabel(TIME_P); ax.set_ylabel('Electric energy (dimensionless)'); ax.set_xlim(0, 50); ax.set_ylim(2e-4, 3e3); ax.set_yticks([1e-2, 1, 1e2]); ax.minorticks_off(); grid(ax)
l1 = key(ax, shown, loc='upper left'); ax.add_artist(l1); key(ax, other, loc='lower right'); ax.set_title('Instability on 128 points per side')
savepanel(fig, 'f4p_b_energy')

# ---------------- c  difference from the grid solution over time for the same runs, and the best possible truncation at bond 64
fig = panel(W4, H); ax = fig.add_subplot(); shown = []; rk = run('rank_' + G128)
for c, mk in CAPS:
    d = run(PAIR(c))
    if d and done(PAIR(c)) and len(errs(d)): q = errs(d); ax.semilogy(q[:, 0], q[:, 1], color=bondc(c), marker=mk); shown.append((f'Bond {c}', dict(color=bondc(c), marker=mk)))
d = run(FUS); other = []
if d and done(FUS) and len(errs(d)): q = errs(d); ax.semilogy(q[:, 0], q[:, 1], color=bondc(64), ls=':', marker='D', **hollow(bondc(64))); other.append(('Bond 64, fused', dict(color=bondc(64), ls=':', marker='D', **hollow(bondc(64)))))
if rk:
    b_ = np.array([(v['t'], 100*v['pairs']['cap_err']['64']) for v in rk['steps'].values()]); b_ = b_[b_[:, 1] > 0]; ax.semilogy(b_[:, 0], b_[:, 1], color=SLATE, ls=(0, (1, 1.5)), lw=1.0); other.append(('Best possible, 64', dict(color=SLATE, ls=(0, (1, 1.5)), lw=1.0)))
ax.set_xlabel(TIME_P); ax.set_ylabel('Difference from grid (%)'); ax.set_xlim(-2, 52); ax.set_ylim(1e-5, 3e3); plain_log(ax, 'y', [0.001, 0.01, 0.1, 1, 10, 100], ['0.001', '0.01', '0.1', '1', '10', '100']); grid(ax)
l1 = key(ax, shown, loc='upper left'); ax.add_artist(l1); key(ax, other, loc='lower right'); ax.set_title('Accuracy over time')
savepanel(fig, 'f4p_c_error')

# ---------------- d  the bond dimension that the grid solution itself needs at tolerance 1e-3: paired and fused sites, 64^4 and 128^4
fig = panel(W4, H); ax = fig.add_subplot()
for tag, col in ((G64, PAL['slate_lt']), (G128, INK)):
    r_ = run('rank_' + tag)
    if not r_: continue
    for lay in ('pairs', 'fused'):
        q = np.array([(v['t'], max(v[lay]['bonds']['0.001'])) for v in r_['steps'].values()]); ax.plot(q[:, 0], q[:, 1], marker='o', color=col, **(dict(ls='-') if lay == 'pairs' else dict(ls=':', **hollow(col))))
ax.set_xlabel(TIME_P); ax.set_ylabel('Bond dimension needed'); ax.set_xlim(-2, 52); ax.set_ylim(0, 270); grid(ax)
l1 = key(ax, [('64 points per side', dict(color=PAL['slate_lt'], lw=1.6)), ('128 points per side', dict(color=INK, lw=1.6))], loc='upper left'); ax.add_artist(l1)
key(ax, [('paired sites', dict(color=INK, ls='-', marker='o')), ('fused sites', dict(color=INK, ls=':', marker='o', **hollow(INK)))], loc='upper left', bbox_to_anchor=(0.0, 0.80)); ax.set_title('What the grid solution needs')
savepanel(fig, 'f4p_d_need')

# ---------------- e  bond dimension along the chain at four times in the 1,024^4 run: first the chain of (x_1, v_1), then that of (x_2, v_2)
fig = panel(W4, H); ax = fig.add_subplot(); d = run(BIG); cap = d['args']['chi']; nb = len(d['steps'][0]['bonds'])
for s_, ls_, mk_ in zip((0, 50, 150, 250), (':', '-.', '--', '-'), ('v', 's', 'D', 'o')): b_ = d['steps'][s_]['bonds']; ax.plot(np.arange(1, nb + 1), b_, marker=mk_, ls=ls_, color=TT, label=f"Time {d['steps'][s_]['t']:.0f}")
ax.axhline(cap, color=RED, lw=0.72, ls='--'); ax.text(0.5, cap + 2.5, f'cap, {cap}', fontsize=5.5, fontweight='bold', color=RED, ha='left', va='bottom'); ax.axvline((nb + 1)/2, color=PAL['slate_xlt'], lw=0.6, zorder=0)
for xc, lab in (((nb + 1)/4 + 1.6, 'chain of $x_1$, $v_1$'), (3*(nb + 1)/4, 'chain of $x_2$, $v_2$')): ax.text(xc, cap*1.16, lab, fontsize=5.8, color=SLATE, ha='center', va='bottom')
ax.set_xlabel('Bond along the chain'); ax.set_ylabel('Bond dimension'); ax.set_ylim(0, cap*1.75); ax.set_xlim(0.3, nb + 0.7); ax.set_xticks([1, 5, 10, 15, nb]); grid(ax)
ax.legend(loc='upper left', ncol=2, columnspacing=0.9, **LEG); ax.set_title('The beam pair fills the cap')
savepanel(fig, 'f4p_e_bond')

# ---------------- f compression over time, g peak memory, h time per step, against resolution
W3 = (174 - 2*3.4)/3; H3 = 44.0; tt = [(n, run(t)) for n, t in LAD if done(t)]; gd = [(n, run(t)) for n, t in ((64, G64), (128, G128)) if done(t)]; fu = [(n, run(f'ts_obl_d2_fused_N{n}_r64')) for n in (64, 128) if done(f'ts_obl_d2_fused_N{n}_r64')]
sec = lambda d: float(np.mean(d['sec'])); pk = lambda d: float(np.max(d['peak_GB']))
def xres(ax): ax.set_xscale('log', base=2); plain_log(ax, 'x', [64, 128, 256, 512, 1024], ['64', '128', '256', '512', '1,024']); ax.set_xlim(52, 1300); ax.set_xlabel('Points per dimension'); grid(ax)
fig = panel(W3, H3); ax = fig.add_subplot()
for (n, d), ls_, mk in zip(tt, (':', '-.', '--', (0, (5, 1.2)), '-'), ('v', 's', 'D', '^', 'o')):
    t_, p_ = tser(d, 'params'); y_ = float(n)**4/p_; ax.semilogy(t_, y_, color=TT, ls=ls_, marker=mk, markevery=50); ax.text(51.2, y_[-1], pw(n), fontsize=5.8, color=TT, ha='left', va='center')
ax.set_xlabel(TIME_P); ax.set_ylabel('Grid points per number stored'); ax.set_xlim(0, 59); ax.set_xticks([0, 10, 20, 30, 40, 50]); ax.set_ylim(30, 1e9); ax.set_yticks([1e2, 1e4, 1e6, 1e8]); ax.minorticks_off(); grid(ax); ax.set_title('Compression over time, bond 64')
savepanel(fig, 'f4p_f_storage')
def cost(name, fn, ylab, ttl, ylim, limit=None):
    fig = panel(W3, H3); ax = fig.add_subplot(); g = [(n, fn(d)) for n, d in gd]; xe = np.array([128, 1024.])
    ax.loglog(*zip(*g), 'o-', color=INK, zorder=5, label='Grid, multilinear'); ax.loglog(xe, g[-1][1]*(xe/128)**4, color=INK, ls=(0, (1, 1.5)), lw=0.9)
    ax.plot([256, 512, 1024], [g[-1][1]*(n/128)**4 for n in (256, 512, 1024)], 'o', ls='none', label='Grid, in proportion to $N^4$', **hollow(INK))
    ax.loglog([n for n, _ in tt], [fn(d) for n, d in tt], 's-', color=TT, zorder=4, label='Tensor train, paired sites')
    if fu: ax.loglog([n for n, _ in fu], [fn(d) for n, d in fu], 's', color=TT, ls=':', zorder=3, label='Tensor train, fused sites', **hollow(TT))
    gsp = [(n, run(f'ts_obl_d2_spec_N{n}')) for n in (64, 128, 256) if done(f'ts_obl_d2_spec_N{n}')]
    if gsp: ax.loglog([n for n, _ in gsp], [fn(d) for n, d in gsp], 'D', color=INK, ls='--', zorder=5, label='Grid, Fourier interpolation', **hollow(INK))
    tim = J('knd/timing_alone.json') or {}; kq = 'sec' if 'time' in name else 'peak_GB'          # the low-rank solver was timed with no other job on the card (knd_timing.sh)
    glr = [(n, tim[f'dlra_d2_N{n}_r128_n4'][kq]) for n in (128, 256) if f'dlra_d2_N{n}_r128_n4' in tim]
    if glr: ax.loglog(*zip(*glr), '^', color=PAL['purple'], ls='--', zorder=5, label='Low-rank solver, rank 128')
    if limit: ax.axhline(limit, color=RED, lw=0.72, ls='--'); ax.text(1000, limit/1.35, f'GPU limit, {limit:g} GB', fontsize=5.4, fontweight='bold', color=RED, va='top', ha='right', bbox=dict(fc='white', ec='none', pad=0.3), zorder=6)
    xres(ax); ax.set_ylabel(ylab); ax.set_ylim(*ylim); tk = [t_ for t_ in (0.1, 1, 10, 100, 1e3, 1e4, 1e5) if ylim[0] <= t_ <= ylim[1]]; plain_log(ax, 'y', tk, [f'{t_:,.0f}' if t_ >= 1 else f'{t_:g}' for t_ in tk])
    ax.legend(loc='upper left', **{**LEG, 'fontsize': 5.6, 'labelspacing': 0.1}); ax.set_title(ttl); savepanel(fig, name)
cost('f4p_g_memory', pk, 'Peak memory (GB)', 'Memory on the GPU', (0.05, 1e8), limit=40)
cost('f4p_h_time', sec, 'Time per step (s)', 'Time per step', (0.1, 1e8))

# ---------------- i  the peak (saturation) electric energy against resolution: the largest grid that fits on the card is not converged; trains at 512^4 and above agree
fig = panel(W3, H3); ax = fig.add_subplot(); eend = lambda d: float(max(s_['ee'] for s_ in d['steps']))
for c, mk in ((64, 'D'), (128, 'o')):
    q = [(n, eend(run(f'ts_obl_d2_pairs_N{n}_r{c}'))) for n in (128, 256, 512, 1024, 2048, 4096, 8192) if done(f'ts_obl_d2_pairs_N{n}_r{c}')]
    if q: ax.plot(*zip(*q), marker=mk, color=bondc(c), label=f'Tensor train, bond {c}', zorder=4)
gm = [(n, eend(run(f'ts_obl_d2_dense_N{n}'))) for n in (64, 128) if done(f'ts_obl_d2_dense_N{n}')]
if gm: ax.plot(*zip(*gm), 'o-', color=INK, ms=4.6, zorder=3, label='Grid, multilinear')
gc = [(n, max(s_['ee'] for s_ in run(f'ts_obl_d2_pairs_N{n}_r128_cubic')['steps'])) for n in (64, 128, 256) if run(f'ts_obl_d2_pairs_N{n}_r128_cubic') and max(s_['t'] for s_ in run(f'ts_obl_d2_pairs_N{n}_r128_cubic')['steps']) >= 40]
if gc: ax.plot(*zip(*gc), marker='s', ls=':', color=TT, ms=3.4, zorder=7, label='Tensor train, cubic, bond 128')
gs = [(n, eend(run(f'ts_obl_d2_spec_N{n}'))) for n in (64, 128, 256) if done(f'ts_obl_d2_spec_N{n}')]
if gs: ax.plot(*zip(*gs), marker='D', ls='--', color=INK, ms=5.4, zorder=6, label='Grid, Fourier', **hollow(INK))
ax.set_xscale('log', base=2); plain_log(ax, 'x', [64, 256, 1024, 8192], ['64', '256', '1,024', '8,192']); ax.set_xlim(52, 10000); ax.set_xlabel('Points per dimension'); grid(ax)
ax.set_ylim(40, 125); ax.set_ylabel('Electric energy at saturation'); ax.legend(loc='lower right', **{**LEG, 'fontsize': 5.6, 'labelspacing': 0.1}); ax.set_title('Saturation against resolution')
savepanel(fig, 'f4p_i_resol')

# Extended Data version (12-27): the slices (f4p_a_slices) and the saturation panel moved to the main phase-space figure (fig_phase.py)
B = Brick('fig4p'); B.row([('a', 'f4p_b_energy'), ('b', 'f4p_c_error'), ('c', 'f4p_d_need'), ('d', 'f4p_e_bond')], gutter=3.4, gap=3.0)
B.row([('e', 'f4p_f_storage'), ('f', 'f4p_g_memory'), ('g', 'f4p_h_time')], gutter=3.4); B.render()
