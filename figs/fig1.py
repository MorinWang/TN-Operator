"""Fig. 1. The two objects of a transport simulation, one step of the method, and what the tensor train costs.
Panels are exported one by one to figs/panels/ and assembled into a flush 180 mm brick (see brick.py)."""
from style import *
from brick import Brick
A = np.load(os.path.join(R, 'fig_assets.npz')); V = np.load(os.path.join(R, 'viz_points.npz')); x0, y0, x1, y1 = A['win']
OBJ = J('objects.json')['0.03']; INK, AX = PAL['ink'], PAL['axis']
def tile(fig, x, y, s, title=None, sub=None):
    ax = axmm(fig, x, y, s, s, frame=True)
    if title: ax.set_title(title, pad=2.6)
    if sub: fig.text((x + s/2)/fig._size_mm[0], (y - 1.3)/fig._size_mm[1], sub, ha='center', va='top', fontsize=5.6, color=PAL['muted'])
    return ax
def flowmap(ax, step=2, lw=0.45):
    ax.set_facecolor(PAL['slate_bg'])
    for Lh in A['lines_h'][::step]: ax.plot(Lh[:, 0], Lh[:, 1], color=C['learned'], lw=lw)
    for Lv in A['lines_v'][::step]: ax.plot(Lv[:, 0], Lv[:, 1], color=C['learned'], lw=lw)
    ax.set_xlim(0, 2*np.pi); ax.set_ylim(0, 2*np.pi)
def callout(fig, a0, a1, box, col=None):
    """Zoom call-out: a box in a0 (data units) joined to the left corners of a1."""
    col = col or PAL['red']; bx, by, bw = box; a0.add_patch(Rectangle((bx, by), bw, bw, fill=False, ec=col, lw=0.75, zorder=5))
    for (p, q) in (((bx + bw, by + bw), (0, 1)), ((bx + bw, by), (0, 0))):
        fig.add_artist(ConnectionPatch(xyA=p, coordsA=a0.transData, xyB=q, coordsB=a1.transAxes, color=col, lw=0.5, ls=(0, (3, 2)), zorder=6, clip_on=False))
    for sp in a1.spines.values(): sp.set_color(col); sp.set_linewidth(0.75)

# ---------------- a  the flow: a coarse reading and the map it generates
S = 31.2; W_a = 2*S + 3.4; H1 = S + 4.2; fig = panel(W_a, H1, layout=None)
ax = tile(fig, 0, 0, S, 'Flow on 64 × 64 points'); w = A['w64']; v = np.abs(w).max(); ax.imshow(w.T, origin='lower', cmap=CM_VORT, vmin=-v, vmax=v, interpolation='nearest')
note(ax, 0.04, 0.045, '4,096 numbers', tone='slate', va='bottom')
ax = tile(fig, S + 3.4, 0, S, 'Flow map of half a step'); flowmap(ax); note(ax, 0.04, 0.045, f"half a step, {OBJ['map_step_N1024']['31']['fourier']:,} numbers", tone='blue', va='bottom')
savepanel(fig, 'f1_a_flow')

# ---------------- b  the field: dye with sharp fronts at every scale
g = (174.0 - 3.6 - W_a - 3*S)/2; fig = panel(3*S + 2*g, H1, layout=None); key = 'lag_dense_N4096_s16'; lo = A[key + '_lo'].astype(float); z512 = A[key + '_z512'].astype(float); z64 = A[key + '_z64'].astype(float); N = 4096; sc = lo.shape[0]/N
a0 = tile(fig, 0, 0, S, 'Dye on 4,096 × 4,096 points'); a0.imshow(lo.T, origin='lower', cmap=CM_DYE, vmin=0, vmax=1, interpolation='bilinear')
a1 = tile(fig, S + g, 0, S, 'Zoom × 8'); a1.imshow(z512.T, origin='lower', cmap=CM_DYE, vmin=0, vmax=1, interpolation='nearest')
a2 = tile(fig, 2*(S + g), 0, S, 'Zoom × 64'); a2.imshow(z64.T, origin='lower', cmap=CM_DYE, vmin=0, vmax=1, interpolation='nearest')
callout(fig, a0, a1, (x0*sc, y0*sc, 512*sc)); callout(fig, a1, a2, (x1 - x0, y1 - y0, 64))
note(a0, 0.04, 0.955, f"front three cells wide\n{OBJ['dye_N4096']['16']['fourier']:,} numbers", tone='blue', va='top')
savepanel(fig, 'f1_b_field')

# ---------------- c  one step of the method, drawn from one real step (1,024 x 1,024 points, bond dimension 64)
Wc, T = 174.0, 26.5; gap = (Wc - 5*T)/4; Hc = T + 16.0; yb = 8.5; fig = panel(Wc, Hc, layout=None); xs = [i*(T + gap) for i in range(5)]
old = V['old'].astype(float); new = V['new'].astype(float); Nn = old.shape[0]; cx = lambda a: a/(2*np.pi)*Nn
bn = [1] + [int(b) for b in V['bonds_new']] + [1]; npar = sum(bn[k]*4*bn[k+1] for k in range(len(bn) - 1))
def head(i, text):
    xc = (xs[i] + 1.6)/Wc; yc = (yb + T + 2.6)/Hc
    fig.text(xc, yc, str(i + 1), ha='center', va='center', fontsize=6.2, fontweight='bold', color='white', bbox=dict(boxstyle='circle,pad=0.22', fc=C['learned'] if i < 2 else C['tt'], ec='none'))
    fig.text((xs[i] + 4.4)/Wc, yc, text, ha='left', va='center', fontsize=6.5, fontweight='bold', color=INK)
def foot(i, text, dy=0.0): fig.text((xs[i] + T/2)/Wc, (yb - 1.5 + dy)/Hc, text, ha='center', va='top', fontsize=5.6, color=PAL['muted'])
ax = axmm(fig, xs[0], yb, T, T, frame=True); wc = V['wc']; vv = np.abs(wc).max(); ax.imshow(wc.T, origin='lower', cmap=CM_VORT, vmin=-vv, vmax=vv, interpolation='nearest'); head(0, 'Read the coarse flow'); foot(0, '64 × 64 = 4,096 numbers')
ax = axmm(fig, xs[1], yb, T, T, frame=True); flowmap(ax); head(1, 'Predict the flow map'); foot(1, 'neural operator or coarse solver')
ax = axmm(fig, xs[2], yb, T, T, frame=True); ax.imshow(old.T, origin='lower', cmap=CM_DYE, vmin=0, vmax=1, interpolation='bilinear', alpha=0.42)
rng = np.random.default_rng(0); sel = rng.choice(len(V['px']), 2200, replace=False); ax.scatter(V['px'][sel], V['py'][sel], s=0.5, c=INK, linewidths=0, rasterized=True)
af, at = cx(V['arr_from']), cx(V['arr_to']); dd = af - at; ok = np.where((np.abs(dd) < Nn/2).all(1) & (np.hypot(dd[:, 0], dd[:, 1]) > 8) & (np.abs(af - Nn/2) < 0.42*Nn).all(1))[0]; pick = []
for i_ in ok:
    if all(np.hypot(*(af[i_] - af[j_])) > 150 for j_ in pick): pick.append(i_)
for i_ in pick[:18]: ax.annotate('', xy=tuple(af[i_] - 6*dd[i_]), xytext=tuple(af[i_]), arrowprops=dict(arrowstyle='-|>', lw=0.7, color=PAL['red'], mutation_scale=4.5, shrinkA=0, shrinkB=0)); ax.plot(*af[i_], 'o', ms=1.6, color=PAL['red'], mec='white', mew=0.25)
ax.set_xlim(0, Nn); ax.set_ylim(0, Nn); head(2, 'Sample and trace back'); foot(2, f"{100*int(V['npts'])/Nn**2:.0f}% of the grid points are read")
ax = axmm(fig, xs[3] + 8.2, yb + 5.2, T - 8.8, T - 6.0); sv = V['sv_mid']; k_ = np.arange(1, len(sv) + 1); ax.fill_between(k_[:64], sv[:64]/sv[0], 1e-6, color=PAL['teal_bg'], lw=0); ax.semilogy(k_[:64], sv[:64]/sv[0], color=C['tt'], lw=1.1)
ax.semilogy(k_[64:], sv[64:]/sv[0], color=PAL['slate_lt'], lw=0.9, ls=(0, (2, 1.5))); ax.axvline(64, color=PAL['red'], lw=0.72, ls='--'); ax.set_xlabel('Index', labelpad=1); ax.set_ylabel('Singular value', labelpad=1)
ax.set_ylim(1e-5, 2); ax.set_yticks([1, 1e-2, 1e-4]); ax.set_xticks([1, 64, 128]); ax.set_xlim(-3, 131); ax.minorticks_off(); ax.text(30, 2.5e-5, 'kept', fontsize=5.4, fontweight='bold', color=C['tt'], ha='center'); ax.text(98, 2.5e-5, 'cut', fontsize=5.4, fontweight='bold', color=PAL['slate'], ha='center')
head(3, 'Fit and truncate'); foot(3, 'least squares, bond dimension 64')
ax = axmm(fig, xs[4], yb, T, T, frame=True); ax.imshow(new.T, origin='lower', cmap=CM_DYE, vmin=0, vmax=1, interpolation='bilinear'); head(4, 'Field at the next time'); foot(4, f'tensor train, {npar:,} numbers')
def arrow(p, q, rad=0.0, ls='-', col=INK, lw=0.9):
    fig.add_artist(FancyArrowPatch((p[0]/Wc, p[1]/Hc), (q[0]/Wc, q[1]/Hc), transform=fig.transFigure, arrowstyle='-|>', mutation_scale=6.5, lw=lw, color=col, shrinkA=0, shrinkB=0, connectionstyle=f'arc3,rad={rad}', linestyle=ls, clip_on=False, zorder=21))
for i in range(4): arrow((xs[i] + T + 1.4, yb + T/2), (xs[i+1] - 1.4, yb + T/2))
arrow((xs[4] + T/2, yb - 4.6), (xs[2] + T/2, yb - 4.6), rad=-0.055, ls=(0, (3, 2)), col=PAL['slate'], lw=0.8); fig.text((xs[3] + T/2)/Wc, 1.1/Hc, 'next step', fontsize=5.6, fontweight='bold', ha='center', va='center', color=PAL['slate'], zorder=40, bbox=dict(fc='white', ec='none', pad=1.5))
savepanel(fig, 'f1_c_step')

# ---------------- d  the field as a tensor train: one core per scale, thumbnails show what each scale resolves
H3 = 42.0; Wd = 57.0; fig = panel(Wd, H3, layout=None); ax = axmm(fig, 0, 0, Wd, H3); ax.set_xlim(0, Wd); ax.set_ylim(0, H3); ax.axis('off'); b = A['bonds_s16']; L = len(b) + 1; xk = 3.0 + np.arange(L)*(Wd - 6.0)/(L - 1); yc = 27.0
for k in range(L - 1): ax.plot([xk[k], xk[k+1]], [yc, yc], color=C['tt'], lw=0.5 + 0.42*np.log2(b[k]), solid_capstyle='butt', zorder=1)
for k in range(L): ax.plot([xk[k], xk[k]], [yc, yc - 3.4], color=AX, lw=0.6, zorder=1); ax.add_patch(FancyBboxPatch((xk[k] - 1.25, yc - 1.25), 2.5, 2.5, boxstyle='round,pad=0,rounding_size=0.45', fc='white', ec=INK, lw=0.6, zorder=2))
ax.text(Wd/2, H3 - 1.0, 'Field as a tensor train, one tensor per scale', ha='center', va='top', fontsize=6.5, fontweight='bold'); ax.text(Wd/2, H3 - 4.6, 'line width shows the bond dimension', ha='center', va='top', fontsize=5.6, color=PAL['muted'])
ts = 12.6; lo16 = A['lag_dense_N4096_s16_lo'].astype(float)
for j, (k, n) in enumerate(((1, 4), (3, 16), (5, 64), (8, 512))):
    xt = 1.2 + j*(Wd - 2.4 - ts)/3; im = lo16[:lo16.shape[0]//n*n, :lo16.shape[0]//n*n].reshape(n, lo16.shape[0]//n, n, lo16.shape[0]//n).mean((1, 3)) if n < 512 else lo16
    a = axmm(fig, xt, 4.0, ts, ts, frame=True); a.imshow(im.T, origin='lower', cmap=CM_DYE, vmin=0, vmax=1, interpolation='nearest'); fig.text((xt + ts/2)/Wd, 2.6/H3, f'{n} × {n}', ha='center', va='top', fontsize=5.6, color=PAL['muted'])
    ax.plot([xk[k], xt + ts/2], [yc - 3.4, 4.0 + ts], color=PAL['slate_lt'], lw=0.5, ls=(0, (2, 1.5)), zorder=0)
savepanel(fig, 'f1_d_train')

# ---------------- e  bond dimension over the scales
fig = panel(35.0, H3); ax = fig.add_subplot(); k_ = np.arange(1, L); ax.fill_between(k_, A['bonds_s0'], A['bonds_s16'], color=PAL['teal_bg'], lw=0)
ax.semilogy(k_, A['bonds_s0'], 'o--', color=C['tt'], mfc='white', mec=C['tt'], mew=0.8, label='Start'); ax.semilogy(k_, A['bonds_s16'], 'o-', color=C['tt'], label='After 8 turnovers')
ax.set_xlabel('Scale, coarse to fine'); ax.set_ylabel('Bond dimension'); ax.set_xticks([1, 4, 8, 11]); ax.set_ylim(1.5, 2500); grid(ax); ax.legend(loc='upper left'); ax.set_title('Where the numbers sit')
savepanel(fig, 'f1_e_bonds')

# ---------------- f  memory of one field: grid against tensor train (measured runs)
fig = panel(37.4, H3); ax = fig.add_subplot(); pts = np.logspace(5.5, 12.6, 50); ax.loglog(pts, 4*pts/1e6, color=C['grid'], label='Grid'); JD = lambda n: J('dye/' + n); JP = lambda n: J('plasma/' + n)
dye = [(N_**2, 4*max(s['params'] for s in JD(f)['steps'])/1e6) for N_, f in ((4096, 'mix_os_N4096_c256.json'), (16384, 'mix_os_N16384_c512.json'), (65536, 'mix_os_N65536_c1024.json')) if JD(f)]      # bond dimensions within about 1.5% of the grid or of the next bond
pla = [(float(N_)**4, 4*max(s['params'] for s in JP(f)['steps'])/1e6) for N_, f in ((64, 'vlasov_os_N64_c96_e3e-4.json'), (128, 'vlasov_os_N128_c96_e3e-4.json'), (256, 'vlasov_os_N256_c96_e3e-4.json'), (1024, 'vlasov_os_N1024_c96_e3e-4.json')) if JP(f) and len(JP(f)['steps']) > 120]
if dye: ax.loglog(*zip(*dye), 'o-', color=C['tt'], label='Tensor train, dye')
if pla: ax.loglog(*zip(*pla), 's--', color=C['tt'], mfc='white', mec=C['tt'], mew=0.8, label='Tensor train, plasma')
ax.axhline(24e3, color=PAL['red'], lw=0.72, ls='--'); ax.axhline(40e3, color=PAL['red'], lw=0.72, ls=':'); ax.text(5e5, 6e4, 'GPUs, 24 and 40 GB', fontsize=5.5, fontweight='bold', color=PAL['red'], ha='left', va='bottom')
ax.set_xlabel('Grid points'); ax.set_ylabel('Memory of one field (MB)'); ax.set_xlim(3e5, 4e12); ax.set_ylim(1e-4, 3e7); ax.set_xticks([1e6, 1e8, 1e10, 1e12]); ax.minorticks_off(); grid(ax); ax.legend(loc='lower right', handlelength=1.3, fontsize=5.5, borderaxespad=0.3); ax.set_title('Memory')
savepanel(fig, 'f1_f_memory')

# ---------------- g  share of the grid points that one step reads
fig = panel(35.2, H3); ax = fig.add_subplot(); rd = {}
for N_, c_, f in ((4096, 64, 'mix_os_N4096_c64.json'), (4096, 128, 'mix_os_N4096_c128.json'), (4096, 256, 'mix_os_N4096_c256.json'), (16384, 256, 'mix_os_N16384_c256.json'), (65536, 256, 'mix_os_N65536_c256.json'), (65536, 384, 'mix_os_N65536_c384.json'), (65536, 512, 'mix_os_N65536_c512.json'), (16384, 512, 'mix_os_N16384_c512.json'), (65536, 768, 'mix_os_N65536_c768.json')):
    d = JD(f)
    if d and d.get('evals_per_step'): rd.setdefault(c_, []).append((N_, 100*float(np.mean(d['evals_per_step']))/N_**2))
for c_, mk in ((64, 'v'), (128, 's'), (256, 'o'), (384, 'D'), (512, '^'), (768, 'P')):
    if c_ in rd: ax.loglog(*zip(*rd[c_]), marker=mk, color=bondc(c_), ls='-', label=f'Bond {c_}')
ax.set_xscale('log', base=2); plain_log(ax, 'x', [4096, 16384, 65536], ['4,096', '16,384', '65,536']); plain_log(ax, 'y', [0.1, 1, 10, 100], ['0.1', '1', '10', '100']); ax.set_ylim(0.06, 900); ax.set_xlim(2900, 93000)
ax.set_xlabel('Grid points per side'); ax.set_ylabel('Grid points read per step (%)'); grid(ax); ax.legend(loc='upper right', ncol=2, columnspacing=0.8, fontsize=5.5); ax.set_title('Work per step')
savepanel(fig, 'f1_g_reads')

B = Brick('fig1'); B.row([('a', 'f1_a_flow'), ('b', 'f1_b_field')], gutter=3.6, gap=3.0); B.row([('c', 'f1_c_step')], gap=3.0)
B.row([('d', 'f1_d_train'), ('e', 'f1_e_bonds'), ('f', 'f1_f_memory'), ('g', 'f1_g_reads')], gutter=3.4); B.render()
