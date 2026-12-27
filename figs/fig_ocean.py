"""Fig. (ocean). Forecast of Lagrangian flow maps in real surface currents (satellite altimetry, two regions, test years 2024-2026).
Every number comes from results/ocean/: eval_grid.json, eval_drifter.json, eval_tracer.json, tt_*.json and the small arrays next to them.
Panels are exported one by one to figs/panels/ and assembled into a flush 180 mm brick (see brick.py).
Colours: deep blue = flow-map operator; purple = networks that forecast the field (rollout solid, one pass dashed or hatched) and the
displacement regression (dotted, open); slate = frozen currents (damped: dashed or hatched); light slate = no motion and climatology;
black = grid computations and observations; teal = tensor train; red = zoom frames and connectors."""
from style import *
from brick import Brick
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import matplotlib.patheffects as pe
RO = os.path.join(R, 'ocean'); JO = lambda n: J('ocean/' + n); INK = PAL['ink']; LAND = ListedColormap([PAL['slate_xlt']]); KMC = 0.25*111.195
NZ = lambda n: (np.load(os.path.join(RO, n), allow_pickle=True) if os.path.exists(os.path.join(RO, n)) else None)
G, Dr, Tr = JO('eval_grid.json'), JO('eval_drifter.json'), JO('eval_tracer.json'); Ex, Dx, Im = NZ('eval_examples.npz'), NZ('eval_drifter_examples.npz'), NZ('eval_tracer_images.npz')
ST = dict(clim=('Climatology', C['still'], '-'), frozen=('Frozen currents', C['frozen'], '-'), damped=('Frozen, damped', C['frozen'], '--'), qg=('QG model', C['solver'], '-.'), qgc=('QG corrected', C['learned2'], '--'), disp=('Displacement', C['fno'], ':'), disp_plain=('Displacement, no base', C['fno'], (0, (1, 1.2))),
          direct=('Forecast, one pass', C['fno'], '--'), ar=('Forecast, rollout', C['fno'], '-'), flowmap=('Flow-map operator', C['learned'], '-'))
SHORT = dict(damped='Damped', qg='QG model', qgc='QG corrected', disp='Displacement', direct='One pass', ar='Rollout', flowmap='Operator')
def barkw(tag):
    col = ST[tag][1]
    if tag == 'disp': return dict(color='white', edgecolor=col, linewidth=0.6, hatch='.....')
    if tag in ('direct', 'damped', 'qgc'): return dict(color=col, edgecolor='white', linewidth=0.3, hatch='/////')
    return dict(color=col, edgecolor='white', linewidth=0.3)
have = [k for k in ST if G and k in G['methods'] and k != 'disp_plain']; days = np.arange(1, 15); REG = dict(gulf='Gulf Stream extension', kuro='Kuroshio extension')
val = lambda x: np.array([np.nan if v is None else v for v in x], dtype=float)
km = lambda tag, sel='all': val([r[0] for r in G['methods'][tag][sel]['km'][:14]]); kmsd = lambda tag, sel='all': np.nan_to_num(val([r[0] for r in G['methods'][tag][sel]['km_sd'][:14]]))
sk = lambda tag, s, q=0, sel='all': 100*(G['methods'][tag][sel]['skill'][s][q] or 0); sksd = lambda tag, s, q=0, sel='all': 100*(G['methods'][tag][sel]['skill_sd'][s][q] or 0)
nseed = lambda tag: len(G['seeds'].get(tag, [])) if G else 0
H1, H2, H3 = 31.5, 37.0, 36.0; rows = []

# ---------------- a  the two regions: sea level anomaly and surface currents on the forecast day, observed drifter tracks
if Ex is not None:
    Th = H1 - 4.2; Tw = Th*48*np.cos(np.deg2rad(36))/28; Wa = 2*Tw + 2.4 + 8.5; fig = panel(Wa, H1, layout=None)
    for i, reg in enumerate(('gulf', 'kuro')):
        ax = axmm(fig, i*(Tw + 2.4), 0, Tw, Th, frame=True); lon, lat = Ex[f'{reg}_lon'], Ex[f'{reg}_lat']; ext = [lon[0]-0.125, lon[-1]+0.125, lat[0]-0.125, lat[-1]+0.125]
        d0 = Ex[f'{reg}_day0'].astype(float); mk = Ex[f'{reg}_mask'] > 0.5
        ax.imshow(np.where(mk, d0[0], np.nan), origin='lower', extent=ext, cmap=CM_VORT, vmin=-0.8, vmax=0.8, interpolation='bilinear', aspect='auto')
        ax.imshow(np.where(mk, np.nan, 1.0), origin='lower', extent=ext, cmap=LAND, interpolation='nearest', aspect='auto'); q = 5; sp = np.hypot(d0[1], d0[2])[2::q, 2::q]
        ax.quiver(lon[2::q], lat[2::q], np.where(sp > 0.15, d0[1][2::q, 2::q], np.nan), np.where(sp > 0.15, d0[2][2::q, 2::q], np.nan), color=INK, scale=22, width=0.0028, headwidth=3.6, headlength=4.2, alpha=0.85)
        ax.plot([lon[24], lon[167], lon[167], lon[24], lon[24]], [lat[16], lat[16], lat[95], lat[95], lat[16]], color=INK, lw=0.5, ls=(0, (3, 2)))
        if Dx is not None:
            for k in np.where(Dx['region'] == i)[0]:
                ax.plot(Dx['obs'][k, :, 0], Dx['obs'][k, :, 1], color=INK, lw=0.9, path_effects=[pe.Stroke(linewidth=1.9, foreground='white'), pe.Normal()]); ax.plot(Dx['obs'][k, 0, 0], Dx['obs'][k, 0, 1], 'o', color=INK, ms=2.0, mec='white', mew=0.4)
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_title(REG[reg], pad=2.6)
    cbar(fig, 2*Tw + 2.4 + 1.4, 3.0, 1.5, Th - 6.0, CM_VORT, -0.8, 0.8, label='Sea level anomaly (m)', ticks=[-0.8, 0, 0.8], ticklabels=['−0.8', '0', '0.8'])
    savepanel(fig, 'oc_a_map'); rows.append(('a', 'oc_a_map'))
else: Wa = 0

# ---------------- b  separation between predicted and true particle positions against lead time (both regions, all test years)
if G is not None:
    Wc = 30.0; Wb = 174 - 2*3.6 - Wa - Wc; fig = panel(Wb, H1); ax = fig.add_subplot(); td = val([r[0] for r in G['true_displacement_km']['all'][:14]])
    fz = km('frozen')                                                              # gain over frozen currents, so that methods a few kilometres apart separate
    for tag in [t for t in have if t not in ('clim', 'frozen')]:
        y = 100*(1 - km(tag)/fz); sd = 100*kmsd(tag)/fz; ok = np.isfinite(y); lab, col, ls = ST[tag]
        if ok.sum() > 3:
            ax.fill_between(days[ok], (y - sd)[ok], (y + sd)[ok], color=col, alpha=0.22, lw=0); ax.plot(days[ok], y[ok], color=col, ls=ls, lw=1.3 if tag == 'flowmap' else 1.0, label=lab, zorder=4 if tag == 'flowmap' else 3)
        else: ax.errorbar(days[ok], y[ok], yerr=sd[ok], color=col, marker='o', ms=2.8, mfc='white', mec=col, mew=0.7, ls=ls, lw=0.9, elinewidth=0.5, capsize=1.2, label=lab, zorder=3)
    ax.axhline(0, color=C['frozen'], lw=1.0, label='Frozen currents', zorder=2)
    ax.set_xlim(1, 14); ax.set_ylim(-3, 24); ax.set_yticks([0, 10, 20]); ax.set_xticks([1, 3, 7, 10, 14]); ax.set_xlabel('Lead time (days)'); ax.set_ylabel('Gain over frozen (%)'); grid(ax)
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.03), handlelength=1.6, labelspacing=0.22, borderaxespad=0.0)
    if 'flowmap' in have:
        f14, o14 = km('frozen')[13], km('flowmap')[13]; note(ax, 0.04, 0.95, f'14 days: {o14:.0f} km\nfrozen: {f14:.0f} km', tone='blue', size=5.2); ax.set_title('Particles in the mapped currents')
    else: ax.set_title('Distance against lead time')
    savepanel(fig, 'oc_b_lead'); rows.append(('b', 'oc_b_lead'))

    # ---------------- c  skill over frozen currents in each test year (7 days; bars = mean over seeds, whiskers = standard deviation over seeds)
    def skill_bars(ax, groups, get, geterr):
        tags = [t for t in have if t not in ('frozen', 'clim')]; wb = 0.82/max(1, len(tags)); top = 0
        for j, tag in enumerate(tags):
            y = [get(tag, g) for g in groups]; e = [geterr(tag, g) for g in groups]; top = max(top, max(a_ + b_ for a_, b_ in zip(y, e)))
            ax.bar(np.arange(len(groups)) - 0.41 + wb*(j + 0.5), y, wb, yerr=e if nseed(tag) > 1 else None, error_kw=dict(lw=0.6, capsize=1.1, ecolor=INK), zorder=3, **barkw(tag))
        ax.axhline(0, color=INK, lw=0.5); ax.set_ylim(min(0, ax.get_ylim()[0]), top/0.44); grid(ax); ax.set_yticks([t for t in np.arange(0, top*1.05 + 1e-9, 5 if top < 25 else 10)])                      # head room for the legend, above the bars
        ax.legend([Patch(**{**barkw(t), **({'linewidth': 0.9, 'hatch': '....'} if t == 'disp' else ({'hatch': '////', 'edgecolor': 'white', 'linewidth': 0.0} if t in ('direct', 'damped', 'qgc') else {}))}) for t in tags], [SHORT[t] for t in tags], loc='upper left', bbox_to_anchor=(-0.03, 1.03), ncol=2, columnspacing=0.5, handlelength=1.25, handleheight=0.9, handletextpad=0.3, labelspacing=0.18, borderaxespad=0.1, fontsize=5.0)
    fig = panel(Wc, H1); ax = fig.add_subplot(); yrs = sorted(G['by_year']); s = 6
    skill_bars(ax, yrs, lambda t, yy: 100*(G['by_year'][yy]['methods'][t]['skill'][s] or 0), lambda t, yy: 100*(G['by_year'][yy]['methods'][t]['skill_sd'][s] or 0))
    ax.set_xticks(range(len(yrs))); ax.set_xticklabels(yrs); ax.set_ylabel('Gain over frozen, 7 days (%)'); ax.set_title('Same gain in each test year')
    savepanel(fig, 'oc_c_years'); rows.append(('c', 'oc_c_years'))
B = Brick('fig_ocean')
if rows: B.row(rows, gutter=3.6, gap=3.0)

# ---------------- d  one forecast: where the water of day 14 came from (northward displacement), true currents, operator, frozen currents
rows = []; We = 33.0 if (Dr is not None and 'drogued' in Dr['groups']) else 0.0; Wf = 32.0; Wd = 174 - 3.6*(2 if We else 1) - We - Wf
if Ex is not None and 'gulf_bwd14_truth' in Ex.files:
    Th = H2 - 4.2; cols = [('truth', 'Observed currents'), ('flowmap', 'Flow-map operator'), ('frozen', 'Frozen currents')]; cols = [c for c in cols if f'gulf_bwd14_{c[0]}' in Ex.files]
    Tw = (Wd - 8.5 - 2.0*(len(cols) - 1))/len(cols); fig = panel(Wd, H2, layout=None); lon, lat = Ex['gulf_lon'], Ex['gulf_lat']; ext = [lon[0]-0.125, lon[-1]+0.125, lat[0]-0.125, lat[-1]+0.125]
    mk = Ex['gulf_mask'] > 0.5; okp = Ex['gulf_bwd14_ok']; tr = Ex['gulf_bwd14_truth'].astype(float)
    for i, (tag, name) in enumerate(cols):
        ax = axmm(fig, i*(Tw + 2.0), 0, Tw, Th, frame=True); d = Ex[f'gulf_bwd14_{tag}'].astype(float)
        ax.imshow(np.where(mk, d[..., 1]*KMC, np.nan), origin='lower', extent=ext, cmap=CM_VORT, vmin=-300, vmax=300, interpolation='nearest', aspect='auto')
        ax.imshow(np.where(mk, np.nan, 1.0), origin='lower', extent=ext, cmap=LAND, interpolation='nearest', aspect='auto'); ax.set_title(name, pad=2.6)
        if tag != 'truth':
            latm = np.deg2rad(lat)[:, None]; e = np.hypot((d[..., 0] - tr[..., 0])*KMC*np.cos(latm), (d[..., 1] - tr[..., 1])*KMC)[okp].mean()
            note(ax, 0.03, 0.05, f'mean error {e:.0f} km', tone='blue' if tag == 'flowmap' else 'slate', va='bottom')
    cbar(fig, len(cols)*(Tw + 2.0) - 0.6, 3.0, 1.5, Th - 6.0, CM_VORT, -300, 300, label='Northward shift in 14 days (km)', ticks=[-300, 0, 300], ticklabels=['−300', '0', '300'])
    savepanel(fig, 'oc_d_maps'); rows.append(('d', 'oc_d_maps'))

# ---------------- e  real drifters, track by track: distance of the operator to the buoy minus that of another method (ocean_buoy_paired.py),
#                   with 95% intervals from a bootstrap over the 166 buoys
BP = JO('buoy_paired_days.json')
if BP is not None:
    fig = panel(We, H2); ax = fig.add_subplot(); ax.axhline(0, color=INK, lw=0.6, zorder=2)
    for key, lab, col, ls in (('truth', 'Currents mapped later', C['grid'], (0, (4, 2))), ('ar', 'Forecast, rollout', C['fno'], '-'), ('direct', 'Forecast, one pass', C['fno'], '--')):
        q = BP['diff'][key]; ax.fill_between(days, q['lo'], q['hi'], color=col, alpha=0.18, lw=0); ax.plot(days, q['mean'], color=col, ls=ls, lw=1.1, label=lab)
    ax.set_xlim(1, 14); ax.set_ylim(-11, 4); ax.set_yticks([-10, -5, 0]); ax.set_xticks([1, 3, 7, 10, 14]); ax.set_xlabel('Lead time (days)'); ax.set_ylabel('Operator minus other (km)'); grid(ax)
    ax.set_title('166 drifting buoys, paired'); ax.legend(loc='lower left', handlelength=1.8, borderaxespad=0.15, fontsize=5.3, labelspacing=0.12)
    note(ax, 0.97, 0.95, f"currents mapped later:\n{BP['hindsight'][13]:.0f} km at 14 days", tone='slate', ha='right', va='top', size=5.2)
    savepanel(fig, 'oc_e_drifter'); rows.append(('e', 'oc_e_drifter'))

# ---------------- f  skill over frozen currents by eddy energy of the release point (7 days)
if G is not None:
    fig = panel(Wf, H2); ax = fig.add_subplot(); s = 6; skill_bars(ax, (1, 2, 3, 4), lambda t, q: sk(t, s, q), lambda t, q: sksd(t, s, q))
    ax.set_xticks(range(4)); ax.set_xticklabels(['calm', '', '', 'energetic']); ax.set_xlabel('Eddy energy quartile'); ax.set_ylabel('Gain over frozen, 7 days (%)'); ax.set_title('Gain holds in energetic water')
    savepanel(fig, 'oc_f_eddy'); rows.append(('f', 'oc_f_eddy'))
if rows: B.row(rows, gutter=3.6, gap=3.0)

# ---------------- g  a tracer patch after 14 days in the true currents, held as a tensor train; each tile magnifies the marked square eight times
rows = []; TT = {L: JO(f'tt_tt_true_L{L}.json') for L in (10, 12, 14, 16, 18)}; DN = {L: JO(f'tt_dense_true_L{L}.json') for L in (10, 12, 14)}; AC = JO('tt_accuracy.json')
TT = {L: q for L, q in TT.items() if q and len(q['steps']) > 14}; DN = {L: q for L, q in DN.items() if q and len(q['steps']) > 14}; Wh = 27.0; Wg = 174 - 2*3.4 - 2*Wh
if TT:
    Lz = max(TT); cz = NZ(f'tt/tt_true_L{Lz}_s14_cascade.npz')
    if cz is not None:
        sq = cz['squares']; n = len(sq); Th = min(H3 - 4.2, (Wg - 3.0*(n - 1))/n); H3 = Th + 4.2; gap = (Wg - n*Th)/max(1, n - 1); fig = panel(Wg, H3, layout=None); axs = []      # the row takes the height of the square tiles
        for i in range(n):
            ax = axmm(fig, i*(Th + gap), 0, Th, Th, frame=True); ax.imshow(cz[f'img{i}'].T, origin='lower', cmap=CM_DYE, vmin=0, vmax=255, interpolation='nearest'); axs.append(ax)
            deg = 16.0/8**i; ax.set_title(f'{deg:g}° across' if deg >= 0.25 else f'{deg*111.2:.1f} km across', pad=2.6)
        for i in range(n - 1):
            m = cz[f'img{i}'].shape[0]; bx, by = (sq[i+1][1] - 8*sq[i][1])*m/8, (sq[i+1][2] - 8*sq[i][2])*m/8
            axs[i].add_patch(Rectangle((bx - 0.5, by - 0.5), m/8, m/8, fill=False, ec=PAL['red'], lw=0.7))
            for (p, q_) in (((bx + m/8, by + m/8), (0, 1)), ((bx + m/8, by), (0, 0))): fig.add_artist(ConnectionPatch(xyA=p, coordsA=axs[i].transData, xyB=q_, coordsB=axs[i+1].transAxes, color=PAL['red'], lw=0.5, ls=(0, (3, 2)), zorder=6, clip_on=False))
        N = TT[Lz]['N']; note(axs[0], 0.04, 0.955, f'{N:,}² cells of {TT[Lz]["cell_m"]:.0f} m\n{TT[Lz]["steps"][-1]["numbers"]/1e6:.1f} million numbers', tone='teal', va='top')
        savepanel(fig, 'oc_g_cascade'); rows.append(('g', 'oc_g_cascade'))
    # ---------------- h  numbers stored against resolution
    fig = panel(Wh, H3); ax = fig.add_subplot(); Ls = sorted(TT); Ns = [2**L for L in Ls]
    ax.loglog(Ns, [float(n_)**2 for n_ in Ns], color=C['grid'], marker='s', label='Grid'); ax.loglog(Ns, [TT[L]['steps'][-1]['numbers'] for L in Ls], color=C['tt'], marker='o', label='Tensor train')
    r = float(Ns[-1])**2/TT[Ls[-1]]['steps'][-1]['numbers']; ax.set_ylim(1e5, 3e12); ax.set_yticks([1e6, 1e8, 1e10, 1e12]); ax.set_yticklabels([f'$10^{{{e}}}$' for e in (6, 8, 10, 12)], fontsize=6.2); ax.minorticks_off()
    ax.set_xscale('log', base=2); plain_log(ax, 'x', Ns, [f'{2**L:,}' if L in (10, 14) else '' for L in Ls]); ax.set_xlabel('Cells per side'); ax.set_ylabel('Numbers stored'); ax.set_title(f'{r:,.0f} times fewer numbers'); grid(ax); ax.legend(loc='upper left', borderaxespad=0.15)

    savepanel(fig, 'oc_h_numbers'); rows.append(('h', 'oc_h_numbers'))
    # ---------------- i  time per step (one day) against resolution
    fig = panel(Wh, H3); ax = fig.add_subplot()
    if DN: ax.loglog([2**L for L in sorted(DN)], [float(np.median(DN[L]['sec'])) for L in sorted(DN)], color=C['grid'], marker='s', label='Grid')
    ax.loglog(Ns, [float(np.median(TT[L]['sec'])) for L in Ls], color=C['tt'], marker='o', label='Tensor train'); ax.set_ylim(0.05, 3e4); ax.set_yticks([1, 10, 100, 1000, 1e4]); ax.set_yticklabels(['1', '10', '100', '1,000', '10,000']); ax.minorticks_off()
    ax.set_xscale('log', base=2); plain_log(ax, 'x', Ns, [f'{2**L:,}' if L in (10, 14) else '' for L in Ls]); ax.set_xlabel('Cells per side'); ax.set_ylabel('Time per day of transport (s)'); ax.set_title('Slower than the grid'); grid(ax); ax.legend(loc='upper left', borderaxespad=0.15)
    Lc = max([L for L in DN if L in TT], default=None)
    if Lc: note(ax, 0.96, 0.05, f'{np.median(TT[Lc]["sec"])/np.median(DN[Lc]["sec"]):.0f}× slower\nat {2**Lc:,}²', tone='slate', ha='right', va='bottom')
    savepanel(fig, 'oc_i_time'); rows.append(('i', 'oc_i_time'))
if rows: B.row(rows, gutter=3.4, gap=3.0)

# ---------------- j  a banded tracer after 7 days on a grid 64 times finer than the data (6 x 6 data cells), carried by each forecast map
if Im is not None and Tr is not None:
    L = 7; fld = 'Current forecast, rollout' if f'gulf_L{L}_ar_zoom64' in Im.files else 'Current forecast, one pass'; ftag = 'ar' if 'rollout' in fld else 'direct'
    cols = [('truth', 'Observed currents'), ('flowmap', 'Flow-map operator'), ('frozen', 'Frozen currents'), (ftag, fld), ('grid025', 'Observed currents')]
    cols = [c for c in cols if (f'gulf_L{L}_{c[0]}_zoom64' in Im.files or (c[0] == 'grid025' and f'gulf_L{L}_grid025' in Im.files))]
    if cols:
        S = 30.6; g5 = (174.0 - len(cols)*S)/max(1, len(cols) - 1); fig = panel(174.0, S + 6.8, layout=None); row = lambda tag: next((c for c in Tr['cases'] if c['region'] == 'gulf' and c['lead'] == L and c['method'] == tag and c['s'] == 64), None)
        for i, (tag, name) in enumerate(cols):
            ax = axmm(fig, i*(S + g5), 0, S, S, frame=True); ax.set_title(name + ('\non the 0.25° data grid' if tag == 'grid025' else '\non a grid 64 times finer'), pad=2.6, linespacing=1.05)
            if tag == 'grid025': zc = Tr['zoom_cells']; w = Tr['window']; im = Im[f'gulf_L{L}_grid025'][zc[0]-w[0]:zc[1]-w[0], zc[2]-w[2]:zc[3]-w[2]]; note(ax, 0.04, 0.045, '6 × 6 cells', tone='slate', va='bottom')
            else:
                im = Im[f'gulf_L{L}_{tag}_zoom64']; q = row(tag)
                if tag == 'truth': note(ax, 0.04, 0.045, f'{im.shape[0]} × {im.shape[1]} cells', tone='slate', va='bottom')
                elif q and q['band'].get('median') is not None: note(ax, 0.04, 0.045, f'{100*q["band"]["mismatch_area"]:.0f}% misplaced over the window', tone='blue' if tag == 'flowmap' else 'slate', va='bottom')
            ax.imshow(im, origin='lower', cmap=CM_DYE, vmin=0, vmax=255, interpolation='nearest')
        savepanel(fig, 'oc_j_tracer'); B.row([('j', 'oc_j_tracer')])
B.render()
