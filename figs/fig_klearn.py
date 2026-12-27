"""Figure of the phase-space learning stream (klearn): one pull-back per LONG step, with the field history over the step predicted.
Every number is read from results/klearn/ (nothing is typed in). Panels are exported to figs/panels/ and assembled by brick.py.
a  field-history error of one long step against its length M, test states in distribution      b  the same out of distribution
c  the same error against the size of the density fluctuation (M = 10)                         d  against the number of training trajectories
e  electric energy of a rollout of the canonical two-stream case (M = 10)                       f  error of f at t = 24 against the exact long step
g  tensor train, 64^4: error against the dense small-step reference over time                  h  tensor train: wall time to t = 24, 64^4 to 1024^4"""
import glob
from style import *
from brick import Brick
RK = os.environ.get('KLEARN_RESULTS', os.path.join(R, 'klearn')); Ms = [5, 10, 20]; W4 = (174 - 3*3.4)/4; H = 38.0
def JK(name):
    f = os.path.join(RK, name); return json.load(open(f)) if os.path.exists(f) else None
A = JK('evalA_final.json'); B = JK('evalB_final.json'); LC = JK('evalA_curve.json'); tt = {os.path.basename(f)[3:-5]: json.load(open(f)) for f in glob.glob(os.path.join(RK, 'tt_N*.json'))}
LIN, MOM = 'L:lin:e2e', 'L:mom:e2e'
METH = [(LIN, 'Learned + linear theory', C['learned'], 'o', '-'), (MOM, 'Learned, moments only', C['learned2'], 's', '-'), ('coarse32i', 'Coarse solver, 32', C['solver'], '^', '-'),
        ('coarse16i', 'Coarse solver, 16', C['solver2'], 'v', '-'), ('linear', 'Linear theory', C['fourier'], 'D', '-'), ('frozen', 'Frozen field', C['frozen'], 'X', '-')]
pct = lambda v: f'{100*v:.1f}%' if v < 0.0995 else f'{100*v:.0f}%'
YT = ([0.001, 0.01, 0.1, 1], ['0.1', '1', '10', '100'])
def blank(name, msg='result pending'):
    fig = panel(W4, H); ax = fig.add_subplot(); ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha='center', va='center', fontsize=5.6, color=PAL['muted']); ax.set_xticks([]); ax.set_yticks([]); savepanel(fig, name)

# ---------------- a, b  field-history error of one long step against M
def vs_M(grp, name, title, keys):
    fig = panel(W4, H); ax = fig.add_subplot()
    for nm, lab, col, mk, ls in METH:
        sm = [A.get(f'M{M}', {}).get('summary', {}).get(nm, {}).get(grp, {}).get('field', {}) for M in Ms]; y = np.array([s.get('mean', np.nan) for s in sm]); e = np.array([s.get('std', 0.0) for s in sm])
        if np.all(np.isnan(y)): continue
        ax.errorbar(Ms, 100*y, yerr=100*e, color=col, marker=mk, ls=ls, label=lab, capsize=1.2, elinewidth=0.5, zorder=3 if nm.startswith('L:') else 2)
    ax.set_xscale('log'); ax.set_yscale('log'); plain_log(ax, 'x', Ms, [str(m) for m in Ms]); ax.set_xlim(4.2, 24); ax.set_ylim(0.03, 9000); plain_log(ax, 'y', [0.1, 1, 10, 100], ['0.1', '1', '10', '100'])
    ax.set_xlabel('Long step (small steps)'); ax.set_ylabel('Field-history error (%)'); grid(ax); ax.set_title(title)
    h, l = ax.get_legend_handles_labels(); sel = [i for i, x in enumerate(l) if x in keys]; ax.legend([h[i] for i in sel], [l[i] for i in sel], loc='upper left', fontsize=5.3, handlelength=1.5, labelspacing=0.15, borderaxespad=0.0)
    s = A['M10']['summary']
    if LIN in s and 'coarse32i' in s: note(ax, 0.97, 0.05, f"{pct(s[LIN][grp]['field']['mean'])} against {pct(s['coarse32i'][grp]['field']['mean'])}\nfor the 32-point solver, 10 steps", tone='blue', ha='right', va='bottom', size=5.2)
    savepanel(fig, name)
if A: vs_M('id', 'kl_a_field', 'One long step, seen family', [m[1] for m in METH[:2]] + [METH[4][1]]); vs_M('ood', 'kl_b_ood', 'Outside the training range', [METH[2][1], METH[3][1], METH[5][1]])
else: blank('kl_a_field'); blank('kl_b_ood')

# ---------------- c  where the learned correction matters: error against the size of the density fluctuation
if A:
    fig = panel(W4, H); ax = fig.add_subplot(); a10 = A['M10']; amp = np.clip(np.nan_to_num(np.array([s['amp'] for s in a10['samples']], float), nan=0.0), 3e-4, None); edges = np.quantile(amp, np.linspace(0, 1, 6)); xc = np.sqrt(edges[:-1]*edges[1:])
    for nm, lab, col, mk, ls in METH[:5]:
        names = [k for k in a10['methods'] if k == nm or k.startswith(nm + ':s')]
        if not names: continue
        v = np.mean([a10['methods'][k]['field'] for k in names], 0); ax.plot(xc, [100*np.median(v[(amp >= edges[i]) & (amp <= edges[i+1])]) for i in range(5)], color=col, marker=mk, ls=ls, label=lab)
    ax.set_xscale('log'); ax.set_yscale('log'); plain_log(ax, 'x', [t_ for t_ in (0.003, 0.01, 0.03, 0.1, 0.3) if xc[0]/1.5 < t_ < xc[-1]*1.5]); ax.set_xlim(xc[0]/1.4, xc[-1]*1.4); ax.set_ylim(0.03, 9000); plain_log(ax, 'y', [0.1, 1, 10, 100], ['0.1', '1', '10', '100'])
    ax.set_xlabel('Density fluctuation (r.m.s.)'); ax.set_ylabel('Field-history error, median (%)'); grid(ax); ax.set_title('Error against nonlinearity'); ax.legend(loc='upper left', fontsize=5.3, ncol=1, handlelength=1.5, labelspacing=0.15, borderaxespad=0.0)
    savepanel(fig, 'kl_c_amp')
else: blank('kl_c_amp')

# ---------------- d  training-set size (moments-only operator), M = 10
if LC and 'M10' in LC:
    fig = panel(W4, H); ax = fig.add_subplot(); sm = LC['M10']['summary']; ns = sorted(int(k.split('-n')[1].split(':')[0]) for k in sm if k.startswith('L:mom-n') and k.count(':') == 2)
    for grp, ls, lab, mfc in (('id', '-', 'Moments only, seen', C['learned2']), ('ood', '--', 'Moments only, outside', 'white')):
        ax.plot(ns, [100*sm[f'L:mom-n{n}:e2e'][grp]['field']['mean'] for n in ns], color=C['learned2'], ls=ls, marker='s', mfc=mfc, mec=C['learned2'] if mfc == 'white' else 'white', mew=0.6 if mfc == 'white' else 0.35, label=lab)
    px = [50] if 'L:lin-n50:e2e' in sm else []; py = [100*sm['L:lin-n50:e2e']['id']['field']['mean']] if px else []
    if A and LIN in A['M10']['summary']: px.append(max(ns)); py.append(100*A['M10']['summary'][LIN]['id']['field']['mean'])
    if px: ax.plot(px, py, color=C['learned'], marker='o', ls='-', label='With linear theory')
    ax.axhline(100*sm['coarse32i']['id']['field']['mean'], color=C['solver'], lw=0.8, ls=(0, (3, 2)), label='Coarse solver, 32')
    ax.set_xscale('log'); ax.set_yscale('log'); plain_log(ax, 'x', ns, [str(n) for n in ns]); ax.set_xlim(ns[0]/1.3, ns[-1]*1.3); ax.set_ylim(0.03, 9000); plain_log(ax, 'y', [0.1, 1, 10, 100], ['0.1', '1', '10', '100'])
    ax.set_xlabel('Training trajectories'); ax.set_ylabel('Field-history error (%)'); grid(ax); ax.set_title('Training-set size'); ax.legend(loc='upper left', fontsize=5.3, ncol=1, handlelength=1.6, labelspacing=0.12, borderaxespad=0.0)
    savepanel(fig, 'kl_d_data')
else: blank('kl_d_data')

# ---------------- e  rollout of the canonical two-stream case: electric energy
if B and 'M10' in B:
    b = B['M10']; tr = [s['traj'] for s in b['samples']]; i0 = tr.index(0) if 0 in tr else 0; t = (np.arange(120) + 0.5)*0.2; fig = panel(W4, H); ax = fig.add_subplot()
    ax.semilogy(t, b['samples'][i0]['ee_ref'], color=C['dense'], lw=2.0, solid_capstyle='round', label='Small steps')
    for nm, lab, col, ls, lw, z in ((LIN + ':s0', 'Learned', C['learned'], '-', 1.0, 3), ('remap', 'Exact long step', 'white', (0, (1, 1.6)), 0.8, 4), ('coarse32i', 'Coarse solver, 32', C['solver'], (0, (3, 1.5)), 0.9, 5)):
        if nm in b['curves']: ax.semilogy(t, b['curves'][nm][i0], color=col, ls=ls, lw=lw, label=lab, zorder=z)
    ax.set_xlabel(TIME_P); ax.set_ylabel('Electric energy'); ax.set_xlim(0, 24); ax.set_xticks([0, 8, 16, 24]); ax.set_ylim(0.3, 3000); ax.set_yticks([1, 10, 100]); ax.yaxis.set_minor_locator(mpl.ticker.NullLocator()); grid(ax); ax.set_title('Rollout with 12 long steps')
    h, l = ax.get_legend_handles_labels(); h = [Line2D([], [], color=C['dense'], lw=0.8, ls=(0, (1, 1.6))) if x == 'Exact long step' else q for q, x in zip(h, l)]
    ax.legend(h, l, loc='upper left', fontsize=5.3, ncol=2, columnspacing=0.8, handlelength=1.4, labelspacing=0.12, borderaxespad=0.0)
    savepanel(fig, 'kl_e_energy')
    # ---------------- f  error of f at the end of the rollout against the exact long step
    fig = panel(W4, H); ax = fig.add_subplot(); names = [m for m in METH[:5] if any(m[0] in B.get(f'M{M}', {}).get('summary', {}) for M in Ms)]; w = 0.8/len(names)
    for j, (nm, lab, col, mk, ls) in enumerate(names):
        sm = [B.get(f'M{M}', {}).get('summary', {}).get(nm, {}).get('all', {}).get('f_end_rm', {}) for M in Ms]
        ax.bar(np.arange(3) + (j - len(names)/2 + 0.5)*w, [100*s.get('mean', np.nan) for s in sm], w, yerr=[100*s.get('std', 0.0) for s in sm], color=col, edgecolor='white', lw=0.3, label=lab, error_kw=dict(capsize=1.2, elinewidth=0.5), zorder=2)
    ax.set_yscale('log'); ax.set_xticks(range(3)); ax.set_xticklabels([f'{m} steps' for m in Ms]); ax.set_ylim(0.03, 30000); plain_log(ax, 'y', [0.1, 1, 10, 100], ['0.1', '1', '10', '100']); ax.set_ylabel('Error of $f$ at time 24 (%)'); grid(ax)
    ax.set_title('Rollouts to time 24'); ax.legend(loc='upper left', fontsize=5.3, ncol=1, handlelength=1.1, labelspacing=0.1, borderaxespad=0.0)
    savepanel(fig, 'kl_f_rollout')
else: blank('kl_e_energy'); blank('kl_f_rollout')

# ---------------- g  tensor train at 64^4 against the dense small-step reference
rows = (('small_M1', 'Small steps', C['tt'], 'o'), ('learned-lin_M10', 'Learned field', C['learned'], 's'), ('coarse32i_M10', 'Coarse-solver field', C['solver'], '^'), ('frozen_M10', 'Frozen field', C['frozen'], 'X'))
if any(f'N64_t0_{k}_c64' in tt for k, *_ in rows):
    fig = panel(W4, H); ax = fig.add_subplot()
    for key, lab, col, mk in rows:
        d = tt.get(f'N64_t0_{key}_c64')
        if d: st = [s for s in d['steps'] if 'err_vs_dense64' in s and s['step'] > 0]; ax.semilogy([s['t'] for s in st], [100*s['err_vs_dense64'] for s in st], color=col, marker=mk, label=f"{lab}, {d['wall']['pullbacks']} pull-backs")
    ax.set_xlabel(TIME_P); ax.set_ylabel('Difference from grid (%)'); ax.set_xlim(2, 25.5); ax.set_xticks([4, 8, 12, 16, 20, 24]); ax.set_ylim(0.3, 30000); plain_log(ax, 'y', [1, 10, 100], ['1', '10', '100']); grid(ax)
    ax.set_title('Tensor train, $64^4$ grid'); ax.legend(loc='upper left', fontsize=5.3, labelspacing=0.12, borderaxespad=0.0, handlelength=1.5)
    savepanel(fig, 'kl_g_tt')
else: blank('kl_g_tt')

# ---------------- h  wall time of the tensor-train runs to t = 24
wall = lambda k: sum(v for q, v in tt[k]['wall'].items() if q != 'pullbacks') if k in tt and 'wall' in tt[k] and len(tt[k]['steps']) > 120//tt[k]['args']['M'] else np.nan
Ns = [64, 256, 1024]; bars = (('small_M1', 'Small steps', C['tt']), ('learned-lin_M10', 'Learned, 10 steps', C['learned']), ('learned-lin_M20', 'Learned, 20 steps', C['learned2']), ('coarse32i_M10', 'Coarse solver, 10 steps', C['solver']))
if tt:
    fig = panel(W4, H); ax = fig.add_subplot(); w = 0.8/len(bars)
    for j, (key, lab, col) in enumerate(bars): ax.bar(np.arange(3) + (j - len(bars)/2 + 0.5)*w, [wall(f'N{N}_t0_{key}_c64') for N in Ns], w, color=col, edgecolor='white', lw=0.3, label=lab, zorder=2)
    ax.set_yscale('log'); ax.set_xticks(range(3)); ax.set_xticklabels([f'${N:,}^4$'.replace(',', '{,}') for N in Ns]); ax.set_ylabel('Wall time to time 24 (s)'); ax.set_xlabel('Grid'); grid(ax); ax.set_ylim(1, 3e7); plain_log(ax, 'y', [1, 10, 100, 1000], ['1', '10', '100', '1,000'])
    ws, wl = wall('N1024_t0_small_M1_c64'), wall('N1024_t0_learned-lin_M10_c64')
    ax.set_title(f'{ws/wl:.0f} times faster on ' + pwb(1024) if np.isfinite(ws) and np.isfinite(wl) else 'One pull-back per long step'); ax.legend(loc='upper left', fontsize=5.3, ncol=1, handlelength=1.1, labelspacing=0.1, borderaxespad=0.0)
    savepanel(fig, 'kl_h_wall')
else: blank('kl_h_wall')

Bk = Brick('fig_klearn'); Bk.row([('a', 'kl_a_field'), ('b', 'kl_b_ood'), ('c', 'kl_c_amp'), ('d', 'kl_d_data')], gutter=3.4, gap=3.0)
Bk.row([('e', 'kl_e_energy'), ('f', 'kl_f_rollout'), ('g', 'kl_g_tt'), ('h', 'kl_h_wall')], gutter=3.4, gap=3.0); Bk.render()
