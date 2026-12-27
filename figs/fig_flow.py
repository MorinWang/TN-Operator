"""Fig. 7: one loop, three problems, and where each part pays (a flowchart of the findings).
a  the three transport problems with real fields from the runs, what supplies the coarse map and what holds the field;
b  the decision chart drawn from the measurements: which map (solver, corrected solver, learned map) and which state (grid, Fourier, tensor train).
All numbers in the boxes are quoted from the result files through the paper; boxes are line art in the palette of style.py."""
import numpy as np, os
from style import *
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch
from brick import Brick

A = np.load(os.path.join(R, 'fig_assets.npz')); SL = lambda n: np.load(os.path.join(R, 'knd', 'slices', n))
EX = np.load(os.path.join(R, 'ocean', 'eval_examples.npz')); TI = np.load(os.path.join(R, 'ocean', 'eval_tracer_images.npz'))
INK = PAL['ink']

def mmax(fig):
    """an axes covering the whole panel in millimetre coordinates"""
    W, H = fig._size_mm; ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off'); return ax
def box(ax, x, y, w, h, title, body=None, col=INK, fill='white', dashed=False, tsize=6.3, bsize=5.5, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=fill, ec=col, lw=lw, ls=(0, (3, 1.6)) if dashed else '-', zorder=2))
    ax.add_patch(FancyBboxPatch((x, y + h - 0.01), w, 0.01, boxstyle='square,pad=0', fc=col, ec='none', zorder=2))
    ty = y + h - 2.0 if body else y + h/2
    ax.text(x + w/2, ty, title, ha='center', va='top' if body else 'center', fontsize=tsize, fontweight='bold', color=col, zorder=3)
    if body: ax.text(x + w/2, y + h - 2.0 - 3.3, body, ha='center', va='top', fontsize=bsize, color=INK, linespacing=1.25, zorder=3)
def diamond(ax, x, y, w, h, text, col=PAL['slate']):
    ax.add_patch(Polygon([(x - w/2, y), (x, y + h/2), (x + w/2, y), (x, y - h/2)], closed=True, fc=PAL['slate_bg'], ec=col, lw=0.8, zorder=2))
    ax.text(x, y, text, ha='center', va='center', fontsize=5.8, fontweight='bold', color=INK, linespacing=1.15, zorder=3)
def arrow(ax, p, q, label=None, lpos=0.5, loff=(0, 1.2), col=PAL['axis'], ha='center', rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=6.5, lw=0.8, color=col, shrinkA=0, shrinkB=0, connectionstyle=f'arc3,rad={rad}', zorder=1))
    if label:
        mx, my = p[0] + lpos*(q[0] - p[0]) + loff[0], p[1] + lpos*(q[1] - p[1]) + loff[1]
        ax.text(mx, my, label, ha=ha, va='center', fontsize=5.6, fontstyle='italic', color=col, zorder=3)
def chip(ax, x, y, text, col, w=None):
    w = w or 0.98*len(text) + 3.0
    ax.add_patch(FancyBboxPatch((x, y - 1.7), w, 3.4, boxstyle='round,pad=0,rounding_size=1.7', fc='white', ec=col, lw=0.7, zorder=2))
    ax.text(x + w/2, y, text, ha='center', va='center', fontsize=5.5, color=col, fontweight='bold', zorder=3); return w
def thumb(fig, x, y, w, h, img, cmap, vmin=None, vmax=None, mask=None, title=None):
    a = axmm(fig, x, y, w, h, frame=True); im = np.where(mask, img, np.nan) if mask is not None else img
    a.imshow(im, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax, interpolation='bilinear', aspect='auto')
    if mask is not None: a.imshow(np.where(mask, np.nan, 1.0), origin='lower', cmap=mpl.colors.ListedColormap([PAL['slate_xlt']]), interpolation='nearest', aspect='auto')
    if title: a.set_title(title, fontsize=5.6, fontweight='normal', pad=1.6, color=INK)
    return a

# ================= a  three problems, one loop
W, H = 174.0, 50.0; fig = panel(W, H, layout=None); ax = mmax(fig); cw = (W - 2*3.0)/3
probs = [('Dye stirred by turbulence', 'two dimensions, fronts 3 cells wide', PAL['blue']),
         ('Plasma in phase space', 'four and six dimensions', PAL['teal']),
         ('Ocean surface currents', 'no closed equations at the data grid', PAL['coral'])]
for i, (ttl, sub, col) in enumerate(probs):
    x0 = i*(cw + 3.0)
    ax.add_patch(FancyBboxPatch((x0 + 0.4, 0.6), cw - 0.8, H - 1.2, boxstyle='round,pad=0,rounding_size=1.6', fc='white', ec=PAL['divider'], lw=0.7, zorder=0))
    ax.text(x0 + 3.0, H - 3.0, ttl, ha='left', va='top', fontsize=6.6, fontweight='bold', color=col); ax.text(x0 + 3.0, H - 7.0, sub, ha='left', va='top', fontsize=5.5, color=PAL['muted'])
# thumbnails: flow (what moves) and field (what is moved) in each problem
tw, th, ty = 19.0, 19.0, 16.5
w64 = A['w256']; thumb(fig, 3.0, ty, tw, th, w64.T, CM_VORT, -np.abs(w64).max(), np.abs(w64).max(), title='flow, 64² read')
d = A['dns_dense_N4096_s16_lo'].astype(float); thumb(fig, 3.0 + tw + 2.0, ty, tw, th, d.T, CM_DYE, 0, 1, title='dye, 4,096²')
x1 = cw + 3.0
s2 = SL('ts_obl_d2_dense_N128_s250_xv.npy'); thumb(fig, x1 + 3.0, ty, tw, th, s2.T, CM_PLASMA, 0, np.percentile(s2, 99.7), title='4D, slice ($x_1$, $v_1$)')
s6 = SL('ts_obl_d3_pairs_N1024_r64_s200_xv.npy'); thumb(fig, x1 + 3.0 + tw + 2.0, ty, tw, th, s6.T, CM_PLASMA, 0, np.percentile(s6, 99.7), title='6D, 1,024 per axis')
x2 = 2*(cw + 3.0); mk = EX['gulf_mask'] > 0.5; sla = EX['gulf_day0'][0]
thumb(fig, x2 + 3.0, ty, 27.0, th, sla, CM_VORT, -0.8, 0.8, mask=mk, title='sea level, Gulf Stream')
tr = TI['gulf_L14_flowmap_full'].astype(float); thumb(fig, x2 + 3.0 + 27.0 + 2.0, ty, 21.0, th, tr, CM_DYE, 0, 1, title='tracer after 14 days')
# what supplies the map and what holds the field
rows = [(('map', 'operator · solver · corrected solver', PAL['blue']), ('field', 'tensor train, 2D', PAL['teal'])),
        (('map', 'electric field of the density modes', PAL['slate']), ('field', 'tensor train, paired sites', PAL['teal'])),
        (('map', 'learned from altimetry', PAL['blue']), ('field', 'tracer as tensor train', PAL['teal']))]
for i, ((k1, v1, c1), (k2, v2, c2)) in enumerate(rows):
    x0 = i*(cw + 3.0) + 3.0
    ax.text(x0, 10.2, k1, ha='left', va='center', fontsize=5.5, color=PAL['muted']); chip(ax, x0 + 6.0, 10.2, v1, c1)
    ax.text(x0, 5.0, k2, ha='left', va='center', fontsize=5.5, color=PAL['muted']); chip(ax, x0 + 6.0, 5.0, v2, c2)
savepanel(fig, 'flow_a_problems')

# ================= b  where each part pays: two decision charts drawn from the measurements
W, H = 174.0, 84.0; fig = panel(W, H, layout=None); ax = mmax(fig); mid = 86.0
ax.plot([mid, mid], [2, H - 2], color=PAL['divider'], lw=0.7)
ax.text(2.0, H - 1.5, 'Which coarse flow map', ha='left', va='top', fontsize=7.0, fontweight='bold', color=PAL['blue_dk']); ax.text(2.0, H - 6.0, 'in the plasma the map follows from the density, with no learning', ha='left', va='top', fontsize=5.4, color=PAL['muted'])
ax.text(mid + 3.0, H - 1.5, 'Which state for the transported field', ha='left', va='top', fontsize=7.0, fontweight='bold', color=PAL['teal'])
# left chart
box(ax, 12.0, 66.0, 60.0, 9.0, 'Flow read on a coarse grid', '64 × 64 modes, or the data grid of the ocean', col=PAL['slate'])
arrow(ax, (42.0, 66.0), (42.0, 60.5))
diamond(ax, 42.0, 53.0, 40.0, 15.0, 'Accurate solver\nof that size?')
box(ax, 1.5, 21.0, 39.0, 19.0, 'Solver + learned correction', 'most accurate where it exists:\n0.53 to 0.84 × the damped solver\nafter 16 steps on a 64² grid\n(turbulence)', col=PAL['coral'], dashed=True)
box(ax, 45.0, 21.0, 39.0, 19.0, 'Learned flow map', 'ocean: 100 km after 14 days;\nforecasts of the currents 104 km,\nquasi-geostrophic model 112 km,\ncorrected 104 km', col=PAL['blue'])
arrow(ax, (22.0, 53.0), (21.0, 40.6), 'yes', lpos=0.3, loff=(-1.6, 0), ha='right')
arrow(ax, (62.0, 53.0), (64.5, 40.6), 'no', lpos=0.3, loff=(1.6, 0), ha='left')
box(ax, 1.5, 2.0, 60.0, 12.0, 'When speed comes first', 'learned map 0.46 ms per step on 256², solver 2.5 ms;\nin batches on 1,024² the solver is faster', col=PAL['blue'], fill=PAL['blue_bg'])
arrow(ax, (21.0, 21.0), (21.0, 14.1), col=PAL['slate_lt'])
# right chart (12-27: maps alone where nothing acts on the field; grid or low-rank factors where they fit; tensor train beyond)
x0 = mid + 2.0
_lr = next((J(f'knd/{t_}.json') for t_ in ('ts_obl_d3_dlra_N64_r32_n4', 'ts_obl_d3_dlra_N64_r32') if (J(f'knd/{t_}.json') or {}).get('finished')), None)
_tim = (J('knd/timing_alone.json') or {}); _lrs = _tim['dlra_d3_N64_r32_n4']['sec'] if 'dlra_d3_N64_r32_n4' in _tim else (float(np.median(_lr['sec'])) if _lr else float('nan'))
box(ax, x0 + 14.0, 66.0, 58.0, 9.0, 'Field carried by the map', 'dye, distribution function or tracer', col=PAL['slate'])
arrow(ax, (x0 + 43.0, 66.0), (x0 + 43.0, 61.5))
diamond(ax, x0 + 43.0, 54.5, 40.0, 14.0, 'Does anything act\non the field?')
box(ax, x0 + 0.0, 32.0, 25.0, 16.0, 'Maps alone', '16 coarse maps carry a\ndye on 16,384² points;\nits diffusion, left out,\nis 3.8%', col=PAL['blue'])
arrow(ax, (x0 + 23.0, 54.5), (x0 + 13.5, 48.1), 'no', lpos=0.45, loff=(-2.0, 1.4), ha='right')
arrow(ax, (x0 + 44.5, 47.6), (x0 + 44.5, 40.5), 'yes', lpos=0.5, loff=(1.6, 0), ha='left')
diamond(ax, x0 + 44.5, 33.5, 35.0, 14.0, 'Fits a grid or\nlow-rank factors?')
box(ax, x0 + 0.0, 6.0, 33.0, 19.5, 'Grid or low-rank solver', f'fastest where they fit:\n6D two-stream {_tim["spec_d3_N32"]["sec"]:.1f} s per step\non a grid with 32 per axis,\n{_lrs:.2f} s with low-rank factors\nand 64 per axis', col=INK)
box(ax, x0 + 37.0, 4.0, 47.0, 21.5, 'Tensor-train pull-back', 'fewest numbers, most time:\n6D wave with 8,192 points per axis\nin 54,488 numbers, 3.2 s per step;\ndamping rate within 0.5% with 1,024;\n100 × slower than low-rank factors\nwhere both run', col=PAL['teal'])
arrow(ax, (x0 + 27.0, 33.5), (x0 + 16.5, 25.6), 'yes', lpos=0.55, loff=(-2.0, 0.6), ha='right')
arrow(ax, (x0 + 62.0, 33.5), (x0 + 62.0, 25.6), 'no', lpos=0.45, loff=(1.6, 0), ha='left')
ax.text(x0 + 84.0, 47.5, 'limits: in 2D a wavelet basis\nis 14 × more compact;\npast saturation the bond\ngrows with the resolution;\nreactions bias the yield', ha='right', va='top', fontsize=5.4, color=PAL['red'], linespacing=1.15)
savepanel(fig, 'flow_b_decide')

B = Brick('fig_flow'); B.row([('a', 'flow_a_problems')]).row([('b', 'flow_b_decide')]); B.render()
