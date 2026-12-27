"""Fig. 3. Transporting a dye that is stored as a tensor train: stability of the pull-back, accuracy, cost, and a zoom into 65,536 x 65,536 points.
Panels are exported one by one to figs/panels/ and assembled into a flush 180 mm brick (see brick.py)."""
from style import *
from brick import Brick
DY = os.path.join(R, 'dye'); JD = lambda n: J('dye/' + n); cmpx = JD('mix_compare.json') or {}; stab = J('stab/mix_compare.json') or {}; INK = PAL['ink']
def lo(tag, s):
    f = os.path.join(DY, f'{tag}_s{s}_lo.npy'); return np.load(f).astype(float) if os.path.exists(f) else None
H = 33.4; S = H - 4.3; g = 1.6; Wa = 44.6

# ---------------- a  difference from the grid computation with the same maps, old and new pull-back
fig = panel(Wa, H); ax = fig.add_subplot()
for key, lab, col, ls, mk in (('sq_N4096_c128', 'Standard, 128', C['frozen'], '--', 'X'), ('os_N4096_c64', 'Least squares, 64', bondc(64), '-', 'v'), ('os_N4096_c128', 'Least squares, 128', bondc(128), '-', 's'), ('os_N4096_c256', 'Least squares, 256', bondc(256), '-', 'o')):
    k = f'{key}|lag_dense_N4096'
    if k in cmpx:
        st = [s for s in sorted(int(s) for s in cmpx[k]) if cmpx[k][str(s)]['rel_l2'] < 50]; y = [100*cmpx[k][str(s)]['rel_l2'] for s in st]; ax.semilogy([0.5*s for s in st], y, marker=mk, color=col, ls=ls, label=lab)
        if key.startswith('sq'): ax.annotate('', xy=(0.5*st[-1], y[-1]*22), xytext=(0.5*st[-1], y[-1]*1.25), arrowprops=dict(arrowstyle='-|>', color=col, lw=0.9, ls='--', mutation_scale=6)); ax.text(0.5*st[-1] - 0.15, y[-1]*7, 'diverges', color=col, fontsize=5.5, fontweight='bold', va='center', ha='right')
ax.set_ylim(0.04, 3e4); ax.set_xlim(1.6, 8.4); ax.set_xticks([2, 4, 6, 8]); plain_log(ax, 'y', [0.1, 1, 10, 100, 1000], ['0.1', '1', '10', '100', '1,000']); ax.set_xlabel('Time (turnover times)'); ax.set_ylabel('Difference from grid (%)'); grid(ax)
ax.legend(loc='upper right', fontsize=5.5, handlelength=1.8, labelspacing=0.12, borderaxespad=0.0, title='Form, bond dimension', title_fontsize=5.2); ax.set_title('Standard and least-squares form')
savepanel(fig, 'f3_a_stability')

# ---------------- b  the fields after four turnover times
fig = panel(3*S + 2*g, S + 4.2, layout=None)
for i, (tag, ttl, tone, txt) in enumerate((('lag_dense_N4096', 'Grid', 'slate', '16.8 million numbers'), ('os_N4096_c128', 'Least-squares form', 'teal', None), ('sq_N4096_c128', 'Standard form', 'coral', None))):
    ax = axmm(fig, i*(S + g), 0, S, S, frame=True); ax.set_title(ttl, pad=2.6); im = lo(tag, 8)
    if im is not None: ax.imshow(im.T[200:800, 200:800], origin='lower', cmap=CM_DYE, vmin=0, vmax=1, interpolation='bilinear')
    d = JD(f'mix_{tag}.json'); k = f'{tag}|lag_dense_N4096'
    if txt is None and d: txt = f"{d['steps'][8]['params']:,} numbers\n" + (f"differs by {100*cmpx[k]['8']['rel_l2']:.1f}%" if cmpx[k]['8']['rel_l2'] < 1 else f"differs by {100*cmpx[k]['8']['rel_l2']:.0f}%")
    note(ax, 0.04, 0.045, txt, tone=tone, va='bottom', size=5.2)
savepanel(fig, 'f3_b_fields')

# ---------------- c  where each pull-back works: error after eight turnover times for every resolution and bond dimension tried
rows = [(1024, 32), (1024, 64), (1024, 96), (1024, 128), (2048, 48), (2048, 64), (2048, 96), (2048, 128), (4096, 64), (4096, 96), (4096, 128)]
def cell(N, c, sch):
    for k in (f'lag_qtt_N{N}_{sch}_c{c}', f'os_qtt_N{N}_c{c}' if sch == 'os' else f'lag_qtt_N{N}_c{c}'):
        q = stab.get(f'{k}|lag_dense_N{N}')
        if q: return 100*q['16']['rel_l2'] if '16' in q else np.inf
    return np.nan
Mx = np.array([[cell(N, c, 'sq'), cell(N, c, 'os')] for N, c in rows]); Wc = 174 - Wa - (3*S + 2*g) - 2*3.6; fig = panel(Wc, H); ax = fig.add_subplot()
ax.imshow(np.log10(np.clip(Mx, 0.3, 100)), cmap=CM_ERR, vmin=np.log10(0.3), vmax=2, aspect='auto')
for i in range(len(rows)):
    for j in range(2):
        v = Mx[i, j]; s = '' if np.isnan(v) else ('diverges' if v > 100 else f'{v:.1f}'); ax.text(j, i, s, ha='center', va='center', fontsize=5.3, fontweight='bold' if v > 100 else 'normal', color='white' if v > 12 else INK)
ax.set_xticks([0, 1]); ax.set_xticklabels(['Standard', 'Least squares'], fontsize=5.4); ax.xaxis.tick_top(); ax.tick_params(length=0, pad=1.5); ax.set_yticks(range(len(rows))); ax.set_yticklabels([str(c) for _, c in rows], fontsize=5.6)
for sp in ax.spines.values(): sp.set_visible(False)
for y in (3.5, 7.5): ax.axhline(y, color='white', lw=1.6)
ax.set_xticks([0.5], minor=True); ax.set_yticks(np.arange(0.5, len(rows) - 1), minor=True); ax.grid(which='minor', color='white', lw=0.6, ls='-'); ax.tick_params(which='minor', length=0)
for y0, lab in ((1.5, '1,024²'), (5.5, '2,048²'), (9.0, '4,096²')): ax.text(-0.5 - 0.52, y0, lab, rotation=90, ha='center', va='center', fontsize=5.6, color=PAL['muted'], transform=ax.transData)
ax.text(-0.5 - 0.08, -0.5 - 0.25, 'Bond', ha='right', va='bottom', fontsize=5.4, color=PAL['muted']); ax.set_title('Difference from grid (%)', pad=3, loc='right')
savepanel(fig, 'f3_c_matrix')

# ---------------- d  the numbers stored follow the length of the front
W4 = (174 - 3*3.4)/4; H2 = 45.0; fig = panel(W4, H2); ax = fig.add_subplot(); mk = {256: 'v', 512: '^', 1024: 'o', 2048: 'D', 4096: 's'}; allp = []
for i, N in enumerate((256, 512, 1024, 2048, 4096)):
    d = J(f'mix_dns_dense_N{N}.json')
    if not d: continue
    p = [(s['tv']/(4/np.pi), s['qtt_params_0.03']) for s in d['steps'] if 'qtt_params_0.03' in s]; allp += p; ax.loglog(*zip(*p), mk[N], color=C['tt'], ms=3.6, label=f'{N:,}²', ls='none', **(dict(mfc='white', mec=C['tt'], mew=0.7) if i % 2 else {}))
xs = np.array([2e2, 4e4]); kq = np.exp(np.mean([np.log(q/l) for l, q in allp])); ax.loglog(xs, kq*xs, color=PAL['slate'], lw=0.7, ls=(0, (4, 3)), zorder=1); note(ax, 0.96, 0.06, f'{kq:.1f} numbers\nper cell of front', tone='teal', va='bottom', ha='right')
ax.set_xlabel('Front length (cells)'); ax.set_ylabel('Numbers stored'); ax.set_xlim(1e2, 1e5); ax.set_ylim(1e3, 1e6); ax.minorticks_off(); grid(ax, 'both'); ax.legend(loc='upper left', ncol=2, fontsize=5.5, handletextpad=0.1, columnspacing=0.5, handlelength=1.0); ax.set_title('Size follows the front')
savepanel(fig, 'f3_d_front')

# ---------------- e  larger grids: difference from the grid where one exists (16,384 squared), and from the run with the largest bond dimension where none can (65,536 squared)
fig = panel(W4, H2); ax = fig.add_subplot(); MK = {256: 'o', 384: 'D', 512: 's', 768: '^'}
for c_ in (256, 512, 768):
    q = JD(f'compare_big_os_N16384_c{c_}.json')
    if q: st = sorted(int(s_) for s_ in q); ax.semilogy([0.5*s_ for s_ in st], [100*q[str(s_)]['rel_l2'] for s_ in st], marker=MK[c_], color=bondc(c_), ls='-')
s6 = JD('selfconv_N65536_os_N65536_c768.json') or {}
for c_ in (256, 384, 512):
    q = s6.get(f'os_N65536_c{c_}|os_N65536_c768')
    if q: st = sorted(int(s_) for s_ in q); ax.semilogy([0.5*s_ for s_ in st], [100*q[str(s_)]['rel_l2'] for s_ in st], marker=MK[c_], color=bondc(c_), ls=':', mfc='white', mec=bondc(c_), mew=0.8)
hs = [Line2D([], [], color=bondc(c_), marker=MK[c_], ls='none') for c_ in (256, 384, 512, 768)] + [Line2D([], [], color=PAL['slate'], ls='-'), Line2D([], [], color=PAL['slate'], ls=':')]
ax.legend(hs, ['Bond 256', 'Bond 384', 'Bond 512', 'Bond 768', '16,384², against grid', '65,536², against bond 768'], loc='upper left', ncol=1, handlelength=1.8, labelspacing=0.12, borderaxespad=0.0)
ax.set_xlim(1.6, 8.4); ax.set_xticks([2, 4, 6, 8]); ax.set_ylim(0.02, 9000); plain_log(ax, 'y', [0.1, 1, 10, 100], ['0.1', '1', '10', '100']); ax.set_xlabel('Time (turnover times)'); ax.set_ylabel('Difference (%)'); grid(ax); ax.set_title('Convergence in the bond dimension')
savepanel(fig, 'f3_e_selfconv')

# ---------------- f  peak memory on the card, g  time per step (both on one RTX 4090)
pk = lambda d: float(np.max(d['peak_GB'])); med = lambda d: float(np.mean(d['sec'][1:]));
def runs(pat, Ns): return [(N, JD(pat.format(N=N))) for N in Ns if JD(pat.format(N=N))]
for name, fn, ylab, ttl, ylim, yt in (('f3_f_memory', pk, 'Peak memory (GB)', 'Memory on the GPU', (0.03, 6000), [0.1, 1, 10, 100, 1000]), ('f3_g_time', med, 'Time per step (s)', 'Time per step', (0.002, 3000), [0.01, 0.1, 1, 10, 100])):
    fig = panel(W4, H2); ax = fig.add_subplot(); gq = {}; tq = {}
    for N, d in runs('mix_lag_dense_N{N}.json', (4096, 16384)) + runs('mix_t_dense_N{N}.json', (1024, 2048)): gq[N] = fn(d)
    for N, d in runs('mix_os_N{N}_c256.json', (16384, 65536)) + runs('mix_t_os_N{N}_c256.json', (1024, 2048, 4096)): tq[N] = fn(d)
    if 4096 not in tq and name == 'f3_f_memory' and JD('mix_os_N4096_c256.json'): tq[4096] = fn(JD('mix_os_N4096_c256.json'))
    g = sorted(gq.items()); t = sorted(tq.items()); ax.loglog(*zip(*g), 'o-', color=C['grid'], label='Grid')
    xe = np.array([g[-1][0], 65536]); ax.loglog(xe, g[-1][1]*(xe/g[-1][0])**2, color=C['grid'], ls=(0, (1, 1.5)), lw=0.9); ax.plot([65536], [g[-1][1]*16], 'o', mfc='white', mec=C['grid'], mew=0.8, ls='none', label='Grid, extrapolated')
    ax.loglog(*zip(*t), 's-', color=bondc(256), label='Tensor train, bond 256')
    t5 = [(N, fn(JD(f'mix_os_N{N}_c512.json'))) for N in (16384, 65536) if JD(f'mix_os_N{N}_c512.json') and len(JD(f'mix_os_N{N}_c512.json')['steps']) > 16]
    if t5: ax.loglog(*zip(*t5), 'D--', color=bondc(512), label='Tensor train, bond 512')
    q = JD('mix_os_N65536_c768.json')
    if q and len(q['steps']) > 16: ax.plot([65536], [fn(q)], '^', color=bondc(768), ls='none', label='Tensor train, bond 768')
    if name == 'f3_f_memory': ax.axhline(24, color=PAL['red'], lw=0.72, ls='--'); ax.text(900, 28, 'GPU limit, 24 GB', fontsize=5.4, fontweight='bold', color=PAL['red'], va='bottom')
    ax.set_xscale('log', base=2); Nt = [1024, 4096, 16384, 65536]; plain_log(ax, 'x', Nt, [f'{n:,}' for n in Nt]); ax.set_xlim(800, 90000); ax.set_ylim(*ylim); plain_log(ax, 'y', yt, [f'{v:,g}' for v in yt]); ax.set_xlabel('Grid points per side'); ax.set_ylabel(ylab); grid(ax); ax.set_title(ttl)
    ax.legend(loc='upper left', fontsize=5.5, handlelength=1.5, labelspacing=0.12, borderaxespad=0.0)
    savepanel(fig, name)

# ---------------- h  zoom cascade of the largest run, drawn from the tensor train by point evaluation
zf = None
for tag in ('os_N65536_c768', 'os_N65536_c512', 'os_N65536_c384', 'os_N65536_c256'):
    for s in (16, 8):
        f = os.path.join(DY, f'{tag}_s{s}_zooms.npz')
        if zf is None and os.path.exists(f): zf = (np.load(f), tag, s)
Z, tag, s = zf; N = int(Z['N']); lev = [k for k in (0, 1, 2, 4) if f'img{k}' in Z]; g5 = 5.0; S = (174.0 - 3*g5)/4; fig = panel(174.0, S + 4.2, layout=None); axs = []
for i, k in enumerate(lev):
    a = axmm(fig, i*(S + g5), 0, S, S, frame=True); a.imshow(Z[f'img{k}'].astype(float).T, origin='lower', cmap=CM_DYE, vmin=0, vmax=1, interpolation='nearest'); wk = Z[f'win{k}']; a.set_title(f'{N:,} × {N:,} points' if k == 0 else f'Zoom × {N//int(wk[2]):,}', pad=2.6); axs.append(a)
for i, k in enumerate(lev[:-1]):
    wk, wn = Z[f'win{k}'], Z[f'win{lev[i+1]}']; sc = Z[f'img{k}'].shape[0]/wk[2]; bx, by, bw = ((wn[0] - wk[0]) % N)*sc - 0.5, ((wn[1] - wk[1]) % N)*sc - 0.5, wn[2]*sc
    axs[i].add_patch(Rectangle((bx, by), bw, bw, fill=False, ec=PAL['red'], lw=0.75, zorder=5))
    for p, q in (((bx + bw, by + bw), (0, 1)), ((bx + bw, by), (0, 0))): fig.add_artist(ConnectionPatch(xyA=p, coordsA=axs[i].transData, xyB=q, coordsB=axs[i+1].transAxes, color=PAL['red'], lw=0.5, ls=(0, (3, 2)), zorder=6, clip_on=False))
    for sp in axs[i+1].spines.values(): sp.set_color(PAL['red']); sp.set_linewidth(0.75)
cbar(fig, S - 12.0, 6.4, 9.0, 1.1, CM_DYE, 0, 1, label='Dye')
for a_, k in zip(axs[1:], lev[1:]): note(a_, 0.04, 0.045, f"{int(Z[f'win{k}'][2]):,} cells across", tone='slate', va='bottom')
d = JD(f'mix_{tag}.json'); note(axs[0], 0.04, 0.955, f"{N*N/1e9:.1f} billion points\n{d['steps'][s]['params']/1e6:.1f} million numbers", tone='teal', va='top')
print('zooms from', tag, 'step', s); savepanel(fig, 'f3_h_zoom')

B = Brick('fig3'); B.row([('a', 'f3_a_stability'), ('b', 'f3_b_fields'), ('c', 'f3_c_matrix')], gutter=3.6, gap=3.0)
B.row([('d', 'f3_d_front'), ('e', 'f3_e_selfconv'), ('f', 'f3_f_memory'), ('g', 'f3_g_time')], gutter=3.4, gap=3.0); B.row([('h', 'f3_h_zoom')]); B.render()
