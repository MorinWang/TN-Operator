"""Fig. 5. Six-dimensional phase space (work stream knd): Vlasov-Poisson in 2, 4 and 6 phase-space dimensions.
Reads results/knd/summary.json, results/knd/<run>.json, results/knd/rank_<run>.json and results/knd/slices/*.npy
(written by code/knd_vlasov.py, knd_analyze.py, knd_rank.py). Panels go to figs/panels/ and are assembled into a flush 180 mm brick.
 a  six dimensions, Landau damping at time 20: f minus its average along x_1 (the travelling filaments), grid at 32^6 against the
    tensor train at the finest grid, one colour range
 b  six dimensions, two-stream at time 40: grid at 32^6 (the train at 32^6 while the grid run is not finished) against the train at 256^6
 c  electric energy of linear Landau damping in six dimensions with the theory slope
 d  two-stream at small amplitude: growth of the density mode along the beams, and of the wave along the diagonal, against linear theory
 e  error of the Landau damping rate against resolution
 f  bond dimension that the grid solutions need (tolerance 1e-3) over time, paired and fused sites
 g  difference from the grid solution against the bond-dimension cap, with the best possible truncation
 h  numbers stored and  i  time per step against resolution, for 2, 4 and 6 dimensions
Names of the tests: Landau damping, strong damping, two-stream; 'wave along the diagonal' marks the variants with a tilted wave vector.
Colours: grid runs C['grid'] (ink) only, tensor trains C['tt'] (teal) only; fused sites = the same teal, open markers, dotted;
theory and best possible truncation slate dashed; zoom frames PAL['red']. Filled markers are measured values."""
from style import *
from brick import Brick
import glob
for f_ in glob.glob(os.path.join(PANELS, 'knd_*.pdf')): os.remove(f_)          # never assemble a stale panel: a missing one stops the build
K = os.path.join(R, 'knd'); S_ = J('knd/summary.json') or dict(runs={}, theory={}); RUNS, TH = S_['runs'], S_['theory']
SLATE = PAL['slate']; TT, INK, RED, NEUT = C['tt'], C['grid'], PAL['red'], PAL['axis']; MK = {1: 'o', 2: 's', 3: '^'}; DIMS = {1: '2D', 2: '4D', 3: '6D'}; TH_LS = dict(color=SLATE, ls='--', lw=0.9)
run = lambda tag: J(f'knd/{tag}.json')
def series(tag, key='ee'):
    d = run(tag); return (None, None) if d is None else (np.array([s['t'] for s in d['steps']]), np.array([s[key] for s in d['steps']]))
def mode(tag, i):
    d = run(tag); return (None, None) if d is None else (np.array([s['t'] for s in d['steps']]), np.array([abs(complex(*s['modes'][i])) for s in d['steps']]))
def sl(tag, n, kind='xv'):
    f = os.path.join(K, 'slices', f'{tag}_s{n}_{kind}.npy'); return np.load(f).astype(float) if os.path.exists(f) else None
done = lambda t: (t in RUNS and RUNS[t]['finished']) or bool((run(t) or {}).get('finished'))      # spectral-grid runs are not in summary.json
first = lambda tags: next((t for t in tags if done(t)), None)
def scib(x, nd=1):
    e = int(np.floor(np.log10(x))); return '$\\mathbf{' + f'{x/10**e:.{nd}f}' + '\\times10^{' + str(e) + '}}$'
hollow = lambda col: dict(mfc='white', mec=col, mew=0.8)
FUSED = dict(ls=':', **hollow(TT))                                           # fused sites: same teal, open markers, dotted
def xres(ax, ticks=(32, 128, 512), lim=(26, 1300)):
    ax.set_xscale('log', base=2); plain_log(ax, 'x', list(ticks), [f'{t:,}' for t in ticks]); ax.set_xlim(*lim); ax.set_xlabel('Points per dimension'); grid(ax)
LEG = dict(fontsize=5.5, handlelength=1.7, labelspacing=0.16, borderaxespad=0.1)
def key(ax, entries, **kw):
    """legend from (label, line properties) pairs: 'what' keys carry the markers of the series, 'how' keys their line styles"""
    return ax.legend(handles=[Line2D([], [], **p) for _, p in entries], labels=[l for l, _ in entries], **{**LEG, **kw})

# ================= a, b  slices of six-dimensional phase space (plane x_1, v_1 through the origin of the other four coordinates)
WA = (174.0 - 3.6)/2; X0 = 5.0; G = 1.6; CB = 0.9 + 1.2 + 3.1 + 2.7; S = (WA - X0 - 2*G - CB)/3; HA = S + 9.4; XS = [X0 + i*(S + G) for i in range(3)]
def tiles(name, ims, exts, titles, notes, cmap, vlim, xlab, vlab, box, bar):
    """grid tile, tensor-train tile, zoom of the second; exts = physical extents (x0, x1, v0, v1); box = zoom window (x0, v0, wx, wv);
    bar = (ticks, tick labels, text above the colour bar or None, label along the colour bar)"""
    fig = panel(WA, HA, layout=None); axs = []
    for i, (im, ext, ttl, nt) in enumerate(zip(ims, exts, titles, notes)):
        ax = axmm(fig, XS[i], 5.4, S, S, frame=True); axs.append(ax); ax.set_title(ttl, pad=2.6)
        ax.imshow(im.T, origin='lower', cmap=cmap, vmin=vlim[0], vmax=vlim[1], interpolation='nearest', aspect='auto', extent=ext)
        if i < 2:
            ax.set_xticks([ext[0], ext[1]]); tl = ax.set_xticklabels(['0', xlab], fontsize=5.6); tl[0].set_ha('left'); tl[1].set_ha('right')      # inward, so that neighbouring tiles do not collide
            ax.tick_params(length=1.6, pad=1.2); ax.set_xlabel('Position $x_1$', labelpad=-4.5, fontsize=5.8)
        if i == 0: ax.set_yticks([ext[2], 0, ext[3]]); ax.set_yticklabels([f'−{vlab}', '0', vlab], fontsize=5.6); ax.set_ylabel('Velocity $v_1$', labelpad=0.5, fontsize=5.8)
        if nt: note(ax, 0.04, 0.045, nt[0], tone=nt[1], va='bottom', size=5.6)
    x0, v0, wx, wv = box; axs[1].add_patch(Rectangle((x0, v0), wx, wv, fill=False, ec=RED, lw=0.75, zorder=5))
    for p, q in (((x0 + wx, v0 + wv), (0, 1)), ((x0 + wx, v0), (0, 0))): fig.add_artist(ConnectionPatch(xyA=p, coordsA=axs[1].transData, xyB=q, coordsB=axs[2].transAxes, color=RED, lw=0.5, ls=(0, (3, 2)), zorder=6, clip_on=False))
    for sp in axs[2].spines.values(): sp.set_color(RED); sp.set_linewidth(0.75)
    xb = XS[2] + S + 0.9; cbar(fig, xb, 5.4, 1.2, S, cmap, vlim[0], vlim[1], ticks=bar[0], ticklabels=bar[1])
    if bar[2]: fig.text(xb/WA, (5.4 + S + 0.9)/HA, bar[2], ha='left', va='bottom', fontsize=5.8)
    fig.text((xb + 1.2 + 3.3)/WA, (5.4 + S/2)/HA, bar[3], ha='left', va='center', rotation=90, fontsize=5.8)
    savepanel(fig, name)
nnote = lambda tag: (f"{RUNS[tag]['params_max']:,} numbers", 'teal') if RUNS[tag]['state'] == 'tt' else (f"{scib(RUNS[tag]['grid_points'])} numbers", 'slate')

# ---- a  Landau damping: f minus its average along x_1; the 32-point grid cannot hold the filaments. One colour range for all three tiles.
ST = 100; gtag = 'lin_sum_d3_dense_N32'; ttag = first([f'lin_sum_d3_pairs_N{n}_r64' for n in (1024, 512, 256)])
if ttag and sl(gtag, ST) is not None and sl(ttag, ST) is not None:
    dev = lambda im: im - im.mean(0, keepdims=True); g_ = dev(sl(gtag, ST)); full = sl(ttag, ST); t_ = dev(full); N = RUNS[ttag]['N']; m = full.shape[0]; zoomed = sl(ttag, ST, 'xvzoom')
    rj = run(ttag); Lx = rj['Lx']; vmx = rj['args']['vmax']; hx, dv = Lx/N, 2*vmx/N; e = int(np.floor(np.log10(np.abs(t_).max()))); vm = np.ceil(0.9*np.abs(t_).max()/10**e)*10**e; full_ext = (0, Lx, -vmx, vmx)
    if zoomed is not None:      # native window of 512 points around x = Lx/2, v_1 = 2: its central 128 x 128 points
        st_ = N//m; vc = int((2.0 + vmx)/dv); z = zoomed[192:320, 192:320] - np.interp(np.arange(vc - 64, vc + 64)/st_, np.arange(m), full.mean(0))[None]; box = ((N//2 - 64)*hx, -vmx + (vc - 64)*dv, 128*hx, 128*dv); zf = N//128
    else: zs = m//8; i0, j0 = m//2 - zs//2, int(m*8/12) - zs//2; z = t_[i0:i0+zs, j0:j0+zs]; box = (i0*Lx/m, -vmx + j0*2*vmx/m, zs*Lx/m, zs*2*vmx/m); zf = 8
    zext = (box[0], box[0] + box[2], box[1], box[1] + box[3]); k_ = vm/10**e; tm = ST*RUNS[ttag]['dt']
    tiles('knd_a_landau', [g_, t_, z], [full_ext, full_ext, zext], [f'Grid, {pwb(32, 6)}', f'Tensor train, {pwb(N, 6)}', f'Time {tm:.0f}, zoom × {zf}'],
          [nnote(gtag), nnote(ttag), ('Landau damping', 'slate')], CM_VORT, (-vm, vm), '4π', '6', box, ([-vm, 0, vm], [f'−{k_:g}', '0', f'{k_:g}'], f'×10$^{{{e}}}$', '$f$ minus its $x_1$ average'))

# ---- b  two-stream: the vortex in phase space
ttag = first([f'ts_obl_d3_pairs_N{n}_r64' for n in (256, 128, 64)]); gtag = first(['ts_obl_d3_dense_N32', 'ts_obl_d3_pairs_N32_r64'])
if ttag and gtag:
    ST = 200; im = sl(ttag, ST); m = im.shape[0]; zs = m//4; i0, j0 = int(0.50*m), int(0.47*m); vm = float(im.max()); isgrid = RUNS[gtag]['state'] == 'dense'; Lx = run(ttag)['Lx']; ext = (0, Lx, -7.0, 7.0)
    box = (i0*Lx/m, -7 + j0*14/m, zs*Lx/m, zs*14/m); zext = (box[0], box[0] + box[2], box[1], box[1] + box[3]); tm = ST*RUNS[ttag]['dt']
    tiles('knd_b_twostream', [sl(gtag, ST), im, im[i0:i0+zs, j0:j0+zs]], [ext, ext, zext], [f'Grid, {pwb(32, 6)}' if isgrid else f'Tensor train, {pwb(32, 6)}', f'Tensor train, {pwb(RUNS[ttag]["N"], 6)}', f'Time {tm:.0f}, zoom × 4'],
          [nnote(gtag), nnote(ttag), ('two-stream', 'slate')], CM_PLASMA, (0, vm), '10π', '7', box, ([0, vm], ['0', f'{vm:.2f}'], None, 'Distribution $f$'))

# ================= c-f  physics against theory, and what the solutions need
W4 = (174 - 3*3.4)/4; H = 45.0; W4B = (174 - 2*3.4)/3
# ---- c  linear Landau damping in six dimensions: electric energy and the theory slope
fig = panel(W4, H); ax = fig.add_subplot(); th = TH.get('landau_k0.5'); tg, eg = series('lin_sum_d3_dense_N32'); big = first([f'lin_sum_d3_pairs_N{n}_r64' for n in (1024, 512, 256, 128)])
if tg is not None: ax.semilogy(tg, eg/eg[0], color=INK, lw=2.0, solid_capstyle='round', label='Grid, multilinear, 32 points')
if done('lin_sum_d3_spec_N32_long'): ts_, es_ = series('lin_sum_d3_spec_N32_long'); ax.semilogy(ts_, es_/es_[0], color=INK, lw=0.9, ls=(0, (3, 1.5)), label='Grid, Fourier, 32 points')
if big:
    lng = 'lin_sum_d3_pairs_N1024_r64_long' if done('lin_sum_d3_pairs_N1024_r64_long') else big
    t, e = series(lng); ax.semilogy(t, e/e[0], color=TT, lw=0.9, label=f'Tensor train, {RUNS[big]["N"]:,} points'); pk = RUNS[big]['fit']; tt_ = np.array([0.5, 60])
    ax.semilogy(tt_, np.exp(pk['peaks_log'][0] + 2*th['gamma']*(tt_ - pk['peaks_t'][0]))/e[0]*1.7, label='Theory', **TH_LS)
    note(ax, 0.035, 0.47, f"rate ${pk['gamma']:.4f}$\ntheory ${th['gamma']:.4f}$", tone='teal', ha='left', size=5.6)
ax.set_xlabel(TIME_P); ax.set_ylabel('Electric energy (relative)'); ax.set_xlim(0, 60); ax.set_xticks([0, 20, 40, 60]); ax.set_ylim(1e-11, 3e1); ax.set_yticks([1e-9, 1e-6, 1e-3, 1]); ax.minorticks_off(); grid(ax); ax.legend(loc='lower left', **{**LEG, 'fontsize': 5.3, 'labelspacing': 0.1}); ax.set_title('Landau damping in 6D')
savepanel(fig, 'knd_c_landau')

# ---- d  two-stream at small amplitude: the density mode along the beams, the run with the wave along the diagonal of (x_1, x_2), linear theory
fig = panel(W4B, H); ax = fig.add_subplot(); t1, a1 = mode('tsl_sum_d1_dense_N4096', 0); t6 = first([f'tsl_obl_d3_pairs_N{n}_r64' for n in (256, 64)]); to = first(['tsl_ob2_d3_pairs_N256_r64', 'tsl_ob2_d2_pairs_N256_r64'])
if t1 is not None: ax.semilogy(t1, a1/a1[0], color=INK, lw=2.0, solid_capstyle='round', label='Grid, 2D')
if t6:
    t, a_ = mode(t6, 0); ax.semilogy(t, a_/a_[0], color=TT, lw=0.9, label='Tensor train, 6D'); fm = RUNS[t6]['fit_modes']['[1, 0, 0]']
    note(ax, 0.97, 0.045, f"growth {fm['model']['gamma']:.4f}\ntheory {TH['twostream_m100']['gamma']:.4f}", tone='teal', ha='right', va='bottom')
if to:
    t, a_ = mode(to, 3 if RUNS[to]['d'] == 3 else 2); ax.semilogy(t, a_/a_[0], color=TT, lw=0.9, ls=(0, (4, 1.2, 1, 1.2)), label='same, wave along\nthe diagonal')
for key_, (ta, tb), y0 in (('twostream_m100', (39, 54), 45.0), ('twostream_m110', (36, 54), 0.22)):      # theory slopes below each curve, labelled on the lines
    if key_ in TH:
        tt_ = np.array([ta, tb]); yy = y0*np.exp(TH[key_]['gamma']*(tt_ - ta)); ax.semilogy(tt_, yy, **TH_LS)
        ax.text(tb + 0.8, yy[1], 'theory', color=SLATE, fontsize=5.4, ha='left', va='center')
ax.set_xlabel(TIME_P); ax.set_ylabel('Mode amplitude (relative)'); ax.set_xlim(0, 60); ax.set_ylim(3e-3, 3e6); ax.set_yticks([1e-2, 1, 1e2, 1e4]); ax.minorticks_off(); grid(ax); ax.legend(loc='upper left', **LEG); ax.set_title('Two-stream growth rates')
savepanel(fig, 'knd_d_twostream')

# ---- e  error of the Landau damping rate against resolution (peaks in 1 <= t <= 20, time step 0.2 everywhere)
fig = panel(W4B, H); ax = fig.add_subplot(); lin = lambda o: o['test'] == 'landau' and o['alpha'] <= 0.05 and o.get('fit') and o['finished'] and o['dt'] == 0.2; thg = TH['landau_k0.5']['gamma']
g = sorted((o['N'], 100*abs(o['gamma_rel_err'])) for k_, o in RUNS.items() if lin(o) and o['state'] == 'dense' and o['d'] == 1 and '_dt' not in k_)
if g: ax.loglog(*zip(*g), 'o-', color=INK, ms=4.4, label='Grid, 2D')
g3 = [(o['N']/1.13, 100*abs(o['gamma_rel_err'])) for o in RUNS.values() if lin(o) and o['state'] == 'dense' and o['d'] == 3]      # drawn a little to the left: at 32 points the three runs agree
if g3: ax.loglog(*zip(*g3), 'D', color=INK, ms=4.2, ls='none', label='Grid, multilinear, 6D')
p3 = sorted((o['N'], 100*abs(o['gamma_rel_err']), k_) for k_, o in RUNS.items() if k_.startswith('lin_sum_d3_pairs') and k_.endswith('_r64') and lin(o))
def rate_err(tag, win=(1.0, 20.0)):
    d = run(tag); t = np.array([s_['t'] for s_ in d['steps']]); ee = np.array([s_['ee'] for s_ in d['steps']]); ly = np.log(np.maximum(ee, 1e-300)); pk_ = []
    for i in range(1, len(ee)-1):
        if ly[i] > ly[i-1] and ly[i] >= ly[i+1]:
            a_ = 0.5*(ly[i-1] - 2*ly[i] + ly[i+1]); b_ = 0.5*(ly[i+1] - ly[i-1]); pk_.append((t[i] - b_/(2*a_)*(t[1]-t[0]), ly[i] - b_*b_/(4*a_)) if a_ < 0 else (t[i], ly[i]))
    pk_ = np.array([q for q in pk_ if win[0] <= q[0] <= win[1]]); return 100*abs(np.polyfit(pk_[:, 0], pk_[:, 1], 1)[0]/2/thg - 1)
if done('lin_sum_d3_spec_N32'): ax.loglog([32*1.13], [rate_err('lin_sum_d3_spec_N32')], 'D', color=INK, ms=4.2, ls='none', label='Grid, Fourier, 6D', **hollow(INK))
cl = [(n, rate_err(f'lin_sum_d3_pairs_N{n}_r64_cubic')) for n in (32, 64) if run(f'lin_sum_d3_pairs_N{n}_r64_cubic') and run(f'lin_sum_d3_pairs_N{n}_r64_cubic').get('finished')]
if cl: ax.loglog(*zip(*cl), 's:', color=PAL['blue'], ms=3.6, label='Tensor train, cubic, 6D', zorder=6)
lr = [(n, rate_err(g_)) for n in (32, 64, 128) for g_ in [first([f'lin_sum_d3_dlra_N{n}_r16_n4', f'lin_sum_d3_dlra_N{n}_r16'])] if g_]
if lr: ax.loglog(*zip(*lr), '^--', color=PAL['purple'], ms=3.6, label='Low-rank solver, 6D', zorder=6)
if p3:
    ax.loglog([q[0] for q in p3], [q[1] for q in p3], '^-', color=TT, ms=3.0, label='Tensor train, 6D'); o = RUNS[p3[-1][2]]
    note(ax, 0.04, 0.04, f"{100*abs(o['fit']['gamma']/thg - 1):.1f}% over 20 time units,\n{100*abs(o['fit_long']['gamma']/thg - 1):.1f}% over 30, at {o['N']:,} points", tone='teal', va='bottom', size=5.2)
xres(ax, (32, 256, 2048, 8192), (24, 10500)); ax.set_ylabel('Error of damping rate (%)'); ax.set_ylim(0.02, 40); plain_log(ax, 'y', [0.1, 1, 10], ['0.1', '1', '10']); ax.legend(loc='upper right', **LEG); ax.set_title('Damping rate against resolution')
savepanel(fig, 'knd_e_rate')

# ---- f  bond dimension the grid solutions need at tolerance 1e-3, over time: test by marker ('what'), site layout by line ('how')
fig = panel(W4B, H); ax = fig.add_subplot()
def need(tag, lay, e='0.001'):
    d = run('rank_' + tag); return (None, None) if d is None or lay not in next(iter(d['steps'].values())) else (np.array([v['t'] for v in d['steps'].values()]), np.array([max(v[lay]['bonds'][e]) for v in d['steps'].values()]))
tests = [('lin_sum_d3_dense_N32', '^', 'Landau damping, 6D'), ('ts_obl_d3_dense_N32', 'v', 'Two-stream, 6D'), ('ts_obl_d2_dense_N64', 's', 'Two-stream, 4D'), ('str_sum_d1_dense_N1024', 'o', 'Strong damping, 2D'),
         ('str_diag_d2_dense_N64', 'D', 'Strong damping, wave\nalong the diagonal, 4D')]; shown = []
for tag, mk, lab in tests:
    for lay in ('pairs', 'fused'):
        t, b = need(tag, 'fused' if '_d1_' in tag else lay)          # with one pair the two layouts are the same train
        if t is None or ('_d1_' in tag and lay == 'fused'): continue
        ax.plot(t, b, marker=mk, color=TT, **({'ls': '-'} if lay == 'pairs' else FUSED))
        if lay == 'pairs': shown.append((lab, dict(marker=mk, color=TT, ls='none')))
ax.set_xlabel(TIME_P); ax.set_ylabel('Bond dimension needed'); ax.set_xlim(-2, 52); ax.set_yscale('log'); ax.set_ylim(0.8, 2e5); plain_log(ax, 'y', [10, 100, 1000], ['10', '100', '1,000']); grid(ax)
l1 = key(ax, shown, loc='upper left', handletextpad=0.2); ax.add_artist(l1)
key(ax, [('paired sites', dict(color=TT, ls='-', marker='s')), ('fused sites', dict(color=TT, marker='s', **FUSED))], loc='lower right', ncol=2, columnspacing=1.0); ax.set_title('Bond that the solution needs')
savepanel(fig, 'knd_f_need')

# ================= g-i  limits and cost
W3 = (174 - 3*3.4)/4; H3 = 45.0
# ---- g  difference from the grid solution against the bond-dimension cap (last compared step), and the best possible truncation
fig = panel(W3, H3); ax = fig.add_subplot(); shown = []; at64 = {}
def scan(prefix, col=0):
    """(cap, difference in per cent, step); col 0: relative to the norm of f, col 1: relative to the norm of the perturbation f - f_eq"""
    pts = []
    for k_, o in RUNS.items():
        if k_.startswith(prefix + '_c') and o.get('err_vs_dense') and o['finished']:
            st = max(o['err_vs_dense'], key=int); pts.append((o['chi_cap'], 100*o['err_vs_dense'][st][col], int(st)))
    return sorted(pts)
for stem, mk, lab in (('scan_ts_obl_d3_{}_N32', '^', 'Two-stream, 6D'), ('scan_ts_obl_d2_{}_N64', 's', 'Two-stream, 4D'), ('scan_str_sum_d2_{}_N64', 'D', 'Strong damping, 4D')):
    for lay in ('pairs', 'fused'):
        p = scan(stem.format(lay))
        if not p: continue
        ax.loglog([q[0] for q in p], [q[1] for q in p], marker=mk, color=TT, **({'ls': '-'} if lay == 'pairs' else FUSED))
        if lay == 'pairs': shown.append((lab, dict(marker=mk, color=TT, ls='none'))); at64[lab] = next((q[1] for q in p if q[0] == 64), None)
        if stem.startswith('scan_ts_obl_d2') and lay == 'pairs':
            rk = run('rank_ts_obl_d2_dense_N64')
            if rk and str(p[-1][2]) in rk['steps']: ce = rk['steps'][str(p[-1][2])]['pairs']['cap_err']; ax.loglog([int(c) for c in ce if 16 <= int(c) <= 128], [100*ce[c] for c in ce if 16 <= int(c) <= 128], **TH_LS)
if False: note(ax, 0.04, 0.04, 'two-stream at bond 64:\n' + ', '.join(f'{at64[k_]:.2f}% in {k_[-2:]}' for k_ in ('Two-stream, 4D', 'Two-stream, 6D') if at64.get(k_)), tone='teal', va='bottom')
ax.set_xscale('log', base=2); plain_log(ax, 'x', [16, 32, 64, 128], ['16', '32', '64', '128']); ax.set_xlim(13, 160); ax.set_ylim(1e-4, 1e4); plain_log(ax, 'y', [0.001, 0.01, 0.1, 1, 10, 100], ['0.001', '0.01', '0.1', '1', '10', '100']); grid(ax)
ax.set_xlabel('Bond dimension'); ax.set_ylabel('Difference from grid (%)'); l1 = key(ax, shown, loc='upper left', handletextpad=0.2); ax.add_artist(l1)
key(ax, [('paired sites', dict(color=TT, ls='-', marker='s')), ('fused sites', dict(color=TT, marker='s', **FUSED)), ('best possible, 4D', TH_LS)], loc='lower left'); ax.set_title('Convergence with the bond')
savepanel(fig, 'knd_g_bond')

# ---- h  numbers stored and  i  time per step against resolution (linear Landau runs, bond cap 64, paired sites)
figh = panel(W3, H3); axh = figh.add_subplot(); figi = panel(W3, H3); axi = figi.add_subplot(); Ns = np.array([32, 1024]); last = None; LSD = {1: '-', 2: '--', 3: ':'}
for d_ in (1, 2, 3):
    axh.loglog(Ns, Ns.astype(float)**(2*d_), color=INK, lw=1.0, ls=LSD[d_])
    p = sorted((o['N'], o['params_max'], o['sec_per_step']) for k_, o in RUNS.items() if (k_.startswith(f'lin_sum_d{d_}_pairs') or k_.startswith('lin_sum_d1_tt')) and o['d'] == d_ and k_.endswith('_r64') and o['finished'] and o['N'] <= 1024)
    q = sorted((o['N'], o['sec_per_step']) for k_, o in RUNS.items() if k_.startswith(f'lin_sum_d{d_}_dense') and '_dt' not in k_ and o['dt'] == 0.2 and o['finished'] and 32 <= o['N'] <= 1024)
    if p:
        n_, par, sec = zip(*p); axh.loglog(n_, par, marker=MK[d_], color=TT); axi.loglog(n_, sec, marker=MK[d_], color=TT)
        if d_ == 3: last = p[-1]
    if q: axi.loglog(*zip(*q), marker=MK[d_], color=INK, ls=LSD[d_])
what = [('Grid', dict(color=INK, ls='-')), ('Tensor train', dict(color=TT, ls='-'))]; how = [(DIMS[d_], dict(color=NEUT, ls=LSD[d_], marker=MK[d_], lw=0.8)) for d_ in (1, 2, 3)]
if last: note(axh, 0.97, 0.015, f'{scib(float(last[0])**6/last[1], 0)} times fewer\nin 6D at {last[0]:,} points', tone='teal', va='bottom', ha='right', size=5.6)
xres(axh); axh.set_ylabel('Numbers stored'); axh.set_ylim(1e-3, 1e22); axh.set_yticks([1e3, 1e9, 1e15, 1e21]); axh.minorticks_off(); xres(axh); l1 = key(axh, what, loc='upper left'); axh.add_artist(l1); key(axh, how, loc='upper right'); axh.set_title('Storage')
xres(axi); axi.set_ylabel('Time per step (s)'); axi.set_ylim(3e-3, 3e4); plain_log(axi, 'y', [0.01, 1, 100], ['0.01', '1', '100']); l1 = key(axi, what, loc='upper left'); axi.add_artist(l1); key(axi, how, loc='upper right'); axi.set_title('Time per step')
savepanel(figh, 'knd_h_storage'); savepanel(figi, 'knd_i_time')

# ---- j  six-dimensional two-stream: electric energy at saturation against resolution; the 32^6 grid is the largest on the card
fig = panel(W3, H3); ax = fig.add_subplot(); pk = lambda t: float(max(s_['ee'] for s_ in run(t)['steps']))
for c, mk in ((64, '^'), (128, 'o')):
    q = [(n, pk(f'ts_obl_d3_pairs_N{n}_r{c}')) for n in (32, 64, 128, 256, 512, 1024, 2048, 4096) if done(f'ts_obl_d3_pairs_N{n}_r{c}')]
    if q: ax.plot(*zip(*q), marker=mk, color=bondc(c), label=f'Tensor train, bond {c}', zorder=4)
if done('ts_obl_d3_dense_N32'): ax.plot([32], [pk('ts_obl_d3_dense_N32')], 'o', color=INK, ms=5.5, zorder=3, label='Grid, multilinear')
if done('ts_obl_d3_spec_N32'): ax.plot([32], [pk('ts_obl_d3_spec_N32')], 'D', color=INK, ms=4.6, zorder=5, label='Grid, Fourier', **hollow(INK))
cq = [(n, pk(f'ts_obl_d3_pairs_N{n}_r64_cubic')) for n in (32, 64, 128) if run(f'ts_obl_d3_pairs_N{n}_r64_cubic') and max(s_['t'] for s_ in run(f'ts_obl_d3_pairs_N{n}_r64_cubic')['steps']) >= 39]
if cq: ax.plot(*zip(*cq), marker='s', ls=':', color=PAL['blue'], ms=3.8, zorder=6, label='Tensor train, cubic, bond 64')
lq = [(n, pk(g_)) for n in (32, 64, 128) for g_ in [first([f'ts_obl_d3_dlra_N{n}_r32_n4', f'ts_obl_d3_dlra_N{n}_r32'])] if g_]
if lq: ax.plot(*zip(*lq), marker='^', ls='--', color=PAL['purple'], ms=3.8, zorder=6, label='Low-rank solver, rank 32')
xres(ax, ticks=(32, 256, 4096), lim=(26, 5200)); ax.set_ylim(0, 4000); ax.set_yticks([0, 1000, 2000, 3000, 4000]); ax.set_yticklabels(['0', '1,000', '2,000', '3,000', '4,000'])
ax.set_ylabel('Electric energy at saturation'); ax.legend(loc='lower right', **LEG); ax.set_title('Two-stream, 6D, resolution')
savepanel(fig, 'knd_j_resol')

# Extended Data version (12-27): the slices and the Landau panel (knd_a, knd_b, knd_c) moved to the main phase-space figure (fig_phase.py)
B = Brick('fig_knd'); B.row([('a', 'knd_d_twostream'), ('b', 'knd_e_rate'), ('c', 'knd_f_need')], gutter=3.4, gap=3.0); B.row([('d', 'knd_g_bond'), ('e', 'knd_h_storage'), ('f', 'knd_i_time'), ('g', 'knd_j_resol')], gutter=3.4); B.render()
