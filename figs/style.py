"""Shared figure style, following ChromaMethyl_Figure_Plotting_SKILL.md (Nature-style 180 mm solid-brick figures).
Arial with TrueType embedding, 5.5-7 pt text at print size, thin slate axes without top and right spines, dotted grid,
one colour per method: learned operator deep blue, tensor train teal, classical solver coral, grid baselines slate.
Every panel is drawn at its final size, exported as its own vector PDF into figs/panels/, and assembled by brick.py."""
import json, os, numpy as np, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, Rectangle, FancyBboxPatch, Circle, ConnectionPatch
from matplotlib.lines import Line2D

PAL = dict(blue='#1D4ED8', blue_dk='#1E40AF', blue_lt='#93B4F5', blue_bg='#EFF6FF', blue_ec='#BFDBFE',
           teal='#0F766E', teal_lt='#5FB8AE', teal_bg='#F0FDFA', teal_ec='#99F6E4',
           coral='#D96B43', coral_lt='#EDB49E', coral_bg='#FDF1EC', purple='#8B5B8D', purple_lt='#C9B1CA', amber='#D98A2B',
           slate='#64748B', slate_lt='#94A3B8', slate_xlt='#CBD5E1', slate_bg='#F8FAFC', ink='#0F172A', axis='#475569', muted='#586270',
           divider='#DCE3EC', red='#B91C1C')
mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'font.size': 6.4, 'axes.labelsize': 6.2, 'axes.titlesize': 6.5, 'axes.titleweight': 'bold', 'axes.titlepad': 3.5,
    'xtick.labelsize': 5.8, 'ytick.labelsize': 5.8, 'legend.fontsize': 5.5, 'legend.frameon': True, 'legend.facecolor': 'white', 'legend.edgecolor': 'none', 'legend.framealpha': 0.88, 'legend.borderpad': 0.25, 'legend.fancybox': False, 'legend.handlelength': 1.5,
    'legend.labelspacing': 0.22, 'legend.borderaxespad': 0.25, 'legend.handletextpad': 0.5, 'legend.columnspacing': 1.0,
    'axes.linewidth': 0.55, 'axes.edgecolor': PAL['axis'], 'axes.labelcolor': PAL['ink'], 'axes.labelpad': 2.0, 'text.color': PAL['ink'],
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True,
    'xtick.color': PAL['ink'], 'ytick.color': PAL['ink'], 'xtick.major.size': 2.0, 'ytick.major.size': 2.0, 'xtick.minor.size': 1.2, 'ytick.minor.size': 1.2,
    'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4, 'xtick.major.pad': 1.6, 'ytick.major.pad': 1.6,
    'lines.linewidth': 1.0, 'lines.markersize': 3.4, 'lines.markeredgewidth': 0.35, 'lines.markeredgecolor': 'white', 'patch.linewidth': 0.4,
    'hatch.linewidth': 0.4, 'grid.color': PAL['slate_xlt'], 'grid.linestyle': ':', 'grid.linewidth': 0.45,
    'savefig.dpi': 600, 'figure.dpi': 150, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold'})
import matplotlib._mathtext as _mt
_mt.SHRINK_FACTOR = 0.9   # exponents of 5.8 pt tick labels stay at 5 pt
MM = 1/25.4
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, '..', 'results'); PANELS = os.path.join(HERE, 'panels'); os.makedirs(PANELS, exist_ok=True)
C = dict(learned=PAL['blue'], learned2=PAL['blue_lt'], solver=PAL['coral'], solver2=PAL['coral_lt'], fno=PAL['purple'], frozen=PAL['slate'], still=PAL['slate_xlt'],
         tt=PAL['teal'], tt2=PAL['teal_lt'], fourier=PAL['amber'], grid=PAL['ink'], dense=PAL['ink'])
TIME_P = 'Time ($\\omega_\\mathrm{p}^{-1}$)'
# colour maps built from the palette: dye (white to deep blue), vorticity (coral, white, blue), phase-space density (navy, teal, amber, cream)
CM_DYE = LinearSegmentedColormap.from_list('dye', ['#FFFFFF', '#DBE7FB', '#8FB0F0', '#3D6FE0', '#1D4ED8', '#16307F', '#0B1B4D'])
CM_VORT = LinearSegmentedColormap.from_list('vort', ['#7A2E17', '#D96B43', '#F3C4B1', '#FFFFFF', '#B5CAF6', '#1D4ED8', '#12297A'])
CM_PLASMA = LinearSegmentedColormap.from_list('plasma2', ['#06122E', '#0B2A5B', '#0F5C73', '#0F766E', '#5FB8AE', '#E9C46A', '#FFF7DC'])
CM_ERR = LinearSegmentedColormap.from_list('err', ['#FFFFFF', '#F6D9CC', '#EDA283', '#D96B43', '#A8401F', '#5E1F0C'])

CM_BOND = LinearSegmentedColormap.from_list('bond', ['#A9DED6', '#5FB8AE', '#0F766E', '#0A4F4A', '#052B28'])
def bondc(chi):
    """One teal ramp for the bond dimension, light (16) to dark (768)."""
    return mpl.colors.to_hex(CM_BOND(float(np.clip((np.log2(chi) - 4.0)/(np.log2(768) - 4.0), 0, 1))))
def pwb(n, D=4):
    """n^D in bold mathtext, for titles and boxed notes."""
    return ('$\\mathbf{' + f'{n:,}'.replace(',', '{,}') + '^{' + str(D) + '}}$')
def cbar(fig, x, y, w, h, cmap, lo, hi, label=None, ticks=None, ticklabels=None):
    """Slim colour bar placed in millimetres."""
    ax = axmm(fig, x, y, w, h); ax.imshow(np.linspace(0, 1, 128)[::-1, None] if h > w else np.linspace(0, 1, 128)[None, :], cmap=cmap, aspect='auto', extent=(0, 1, lo, hi) if h > w else (lo, hi, 0, 1))
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_linewidth(0.4)
    if h > w: ax.set_xticks([]); ax.yaxis.tick_right(); ax.set_yticks(ticks if ticks is not None else [lo, hi]); ax.set_yticklabels(ticklabels if ticklabels is not None else [f'{lo:g}', f'{hi:g}'], fontsize=5.5); ax.tick_params(length=1.5, pad=1)
    else: ax.set_yticks([]); ax.set_xticks(ticks if ticks is not None else [lo, hi]); ax.set_xticklabels(ticklabels if ticklabels is not None else [f'{lo:g}', f'{hi:g}'], fontsize=5.5); ax.tick_params(length=1.5, pad=1)
    if label and h > w: ax.yaxis.set_label_position('right'); ax.set_ylabel(label, fontsize=5.6, labelpad=1.5, rotation=270, va='bottom')
    elif label: ax.set_xlabel(label, fontsize=5.6, labelpad=1)
    return ax
def J(name):
    f = os.path.join(R, name); return json.load(open(f)) if os.path.exists(f) else None
def panel(w_mm, h_mm, **kw):
    """A panel figure at its final printed size; constrained layout fills the canvas so that the assembler scales it by about one."""
    kw.setdefault('layout', 'constrained'); fig = plt.figure(figsize=(w_mm*MM, h_mm*MM), facecolor='white', **kw)
    if kw['layout'] == 'constrained': fig.get_layout_engine().set(w_pad=0.2/72, h_pad=0.2/72, wspace=0.02, hspace=0.02)
    fig._size_mm = (w_mm, h_mm); return fig
def axmm(fig, x, y, w, h, frame=False, **kw):
    """Axes placed in millimetres from the bottom-left corner of a panel made with layout=None."""
    W, H = fig._size_mm; ax = fig.add_axes([x/W, y/H, w/W, h/H], **kw)
    if frame: image_frame(ax)
    return ax
def image_frame(ax, lw=0.55, color=None):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_linewidth(lw); sp.set_color(color or PAL['axis'])
def grid(ax, axis='y'): ax.grid(axis=axis, ls=':', lw=0.45, color=PAL['slate_xlt'], zorder=0)
def note(ax, x, y, s, color=None, tone='blue', ha='left', va='top', size=5.4, **kw):
    """Bold annotation in a rounded light box, as in the skill."""
    fc, ec = {'blue': (PAL['blue_bg'], PAL['blue_ec']), 'teal': (PAL['teal_bg'], PAL['teal_ec']), 'slate': (PAL['slate_bg'], PAL['slate_xlt']), 'coral': ('#FEF2F2', '#FECACA')}[tone]
    col = color or {'blue': PAL['blue_dk'], 'teal': PAL['teal'], 'slate': PAL['ink'], 'coral': PAL['red']}[tone]
    return ax.text(x, y, s, transform=kw.pop('transform', ax.transAxes), ha=ha, va=va, fontsize=size, fontweight='bold', color=col, bbox=dict(boxstyle='round,pad=0.24', fc=fc, ec=ec, lw=0.5), **kw)
def plain_log(ax, axis='x', ticks=None, labels=None):
    """Log axis with plain tick labels and no minor ticks."""
    a = ax.xaxis if axis == 'x' else ax.yaxis
    if ticks is not None: a.set_ticks(ticks); a.set_ticklabels(labels if labels is not None else [f'{t:,}' if t >= 1 else f'{t:g}' for t in ticks])
    a.set_minor_locator(mpl.ticker.NullLocator())
SOURCE = os.path.join(HERE, 'source_data'); os.makedirs(SOURCE, exist_ok=True)
def _num(v):
    try: return float(v)
    except (TypeError, ValueError): return str(v)
def dump_source(fig, name):
    """Source data of one panel: every plotted series as the numbers drawn (lines and markers, scatter points, bars,
    error-bar and stem segments, filled bands), one row per point, in source_data/NAME.csv; images as NAME_ax<i>_img<k>.npy.
    Written automatically by savepanel, so the files always match the figure."""
    import csv
    rows = []; k_img = 0
    for ai, ax in enumerate(fig.axes):
        if not ax.get_visible(): continue
        ttl, xl, yl = ax.get_title(), ax.get_xlabel(), ax.get_ylabel()
        for ln in ax.get_lines():
            lab = ln.get_label(); lab = '' if lab.startswith('_') else lab
            try: x = np.atleast_1d(ln.get_xdata()); y = np.atleast_1d(ln.get_ydata())
            except Exception: continue
            if len(x) == 0 or len(x) != len(y): continue
            for xi, yi in zip(x, y): rows.append([ai, ttl, 'line', lab, xl, yl, _num(xi), _num(yi), '', ''])
        for axis_, kind_ in ((ax.xaxis, 'xtick'), (ax.yaxis, 'ytick')):
            for tl in axis_.get_ticklabels():
                if tl.get_text(): pos = tl.get_position(); rows.append([ai, ttl, kind_, tl.get_text(), xl, yl, _num(pos[0]), _num(pos[1]), '', ''])
        bar_ids = set()
        for cont in ax.containers:
            if type(cont).__name__ == 'BarContainer':
                lab = cont.get_label() if cont.get_label() and not cont.get_label().startswith('_') else ''
                for r in cont.patches:
                    bar_ids.add(id(r)); rows.append([ai, ttl, 'bar', lab, xl, yl, r.get_x(), r.get_y(), r.get_width(), r.get_height()])
        for coll in ax.collections:
            kind = type(coll).__name__; lab = coll.get_label(); lab = '' if (lab or '').startswith('_') else lab
            if kind == 'PathCollection':
                for (xi, yi) in np.asarray(coll.get_offsets()): rows.append([ai, ttl, 'point', lab, xl, yl, _num(xi), _num(yi), '', ''])
            elif kind == 'LineCollection':
                for seg in coll.get_segments():
                    if len(seg) >= 2: rows.append([ai, ttl, 'segment', lab, xl, yl, _num(seg[0][0]), _num(seg[0][1]), _num(seg[-1][0]), _num(seg[-1][1])])
            elif kind in ('PolyCollection', 'FillBetweenPolyCollection'):
                for path in coll.get_paths():
                    for (xi, yi) in path.vertices: rows.append([ai, ttl, 'band_outline', lab, xl, yl, _num(xi), _num(yi), '', ''])
        for im in ax.images:
            arr = im.get_array(); arr = arr.filled(np.nan) if np.ma.isMaskedArray(arr) else np.asarray(arr)
            f = f'{name}_ax{ai}_img{k_img}.npy'; np.save(os.path.join(SOURCE, f), np.asarray(arr, dtype=np.float32) if arr.dtype != object else arr)
            ext = im.get_extent(); rows.append([ai, ttl, 'image', f, xl, yl, ext[0], ext[2], ext[1] - ext[0], ext[3] - ext[2]]); k_img += 1
    with open(os.path.join(SOURCE, name + '.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['axes', 'axes_title', 'kind', 'series', 'x_label', 'y_label', 'x', 'y', 'width_or_x1', 'height_or_y1']); w.writerows(rows)
def savepanel(fig, name):
    try: dump_source(fig, name)
    except Exception as e: print('source data not written for', name, e)
    out = os.path.join(PANELS, name + '.pdf'); fig.savefig(out, format='pdf', dpi=600, bbox_inches='tight', pad_inches=0.02, facecolor='white'); plt.close(fig); return out
# ---- older single-canvas helpers, kept for the draft scripts of the work streams
def label(ax, s, dx=-0.02, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=8.4, fontweight='bold', va='bottom', ha='right', color=PAL['ink'])
def save(fig, name):
    out = os.path.join(HERE, name); fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=220); plt.close(fig)
