"""Numbers that the manuscript quotes about the runs of 27 December 2026 (low-rank Vlasov solver, dye alternatives, direct dye solution),
read from the result files in results/knd, results/dye_base and results/knd/timing_alone.json. Prints them and writes results/paper_values_1227.json.
usage: python3 code/paper_values.py"""
import json, os, sys, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results/knd'); miss = []
def run(t):
    f = f'{R}/{t}.json'; return json.load(open(f)) if os.path.exists(f) else None
def fin(t): d = run(t); return d is not None and d.get('finished')
def first(tags):
    for t in tags:
        if fin(t): return t
    miss.append(tags[0]); return None
def at(t, T, key='ee'):
    d = run(t); s = [x for x in d['steps'] if abs(x['t'] - T) < 1e-6]; return s[0][key] if s else float('nan')
def peak(t): return max(s['ee'] for s in run(t)['steps'])
def obl(t, T):
    d = run(t); s = [x for x in d['steps'] if abs(x['t'] - T) < 1e-6][0]; i = (2, 4) if d['d'] == 2 else (4,); return float(np.mean([np.hypot(*s['modes'][j]) for j in i]))      # 4D: modes (1,1) and (1,-1); 6D: mode (1,1,1), as in the earlier analysis of the grid run
def lr(d, N, r, sfx=''):       # the run with four integrator steps per 0.2 and, where it exists, the comparison with the fine-step grid
    return first([f'ts_obl_d{d}_dlra_N{N}_r{r}_n4e{sfx}', f'ts_obl_d{d}_dlra_N{N}_r{r}_n4{sfx}'])
def err(d, N, r, T=40):
    for t in (f'ts_obl_d{d}_dlra_N{N}_r{r}_n4e', f'ts_obl_d{d}_dlra_N{N}_r{r}_n4'):
        dd = run(t)
        if dd and dd.get('finished') and dd['args'].get('ref_mult') == 4:
            v = at(t, T, 'err_ref')
            if v == v: return 100*v
    miss.append(f'err d{d} N{N} r{r}'); return float('nan')
def f1(x): return f'{x:.1f}'
def comma(x): return f'{x:,.0f}'
def pct(x): return f'{x:.0f}' if x >= 9.95 else (f'{x:.1f}' if x >= 0.95 else f'{x:.2f}')
def sci(x):
    e = int(np.floor(np.log10(x))); return f'${x/10**e:.1f}\\times10^{{{e}}}$'
def P(tag, fn, fmt):
    return fmt(fn(tag)) if tag else '??'
V = {}; TIM = json.load(open(f'{R}/timing_alone.json'))
# ---- four dimensions
for N in (64, 128):
    for r in (16, 32, 64, 128, 256):
        if N == 64 and r == 256: continue
        V[f'S4N{N}R{r}'] = P(lr(2, N, r), peak, f1); V[f'E4N{N}R{r}'] = pct(err(2, N, r)); V[f'F4N{N}R{r}'] = P(lr(2, N, r), lambda t: at(t, 50), f1)
for r in (64, 128, 256): V[f'S4N256R{r}'] = P(lr(2, 256, r), peak, f1)
V['GRID4S'] = f1(peak('ts_obl_d2_spec_N128_dt05')); V['GRID4F'] = f1(at('ts_obl_d2_spec_N128_dt05', 50)); V['GRID4S64'] = f1(peak('ts_obl_d2_spec_N64_dt05'))
V['F4N128R128N2'] = f1(at('ts_obl_d2_dlra_N128_r128', 50)); V['F4N128R128N8'] = P(first(['ts_obl_d2_dlra_N128_r128_n8']), lambda t: at(t, 50), f1)
V['T4N128R128'] = f"{TIM['dlra_d2_N128_r128_n4']['sec']:.2f}"; V['T4N64R64'] = f"{TIM['dlra_d2_N64_r64_n4']['sec']:.2f}"; V['T4N256R256'] = f"{TIM['dlra_d2_N256_r256_n4']['sec']:.1f}"
V['TG4N64'] = f"{TIM['spec_d2_N64']['sec']:.2f}"; V['TG4N128'] = f"{TIM['spec_d2_N128']['sec']:.2f}"; V['TG6N32'] = f"{TIM['spec_d3_N32']['sec']:.1f}"
for r in (128, 256):
    t = first([f'ts_obl_d2_dlra_N128_r{r}_n4_long'])
    V[f'L4R{r}T100'] = P(t, lambda x: at(x, 100), f1); V[f'L4R{r}T150'] = P(t, lambda x: at(x, 150), f1); V[f'L4R{r}OB'] = P(t, lambda x: obl(x, 100), sci)
t = first(['ts_obl_d2_dlra_N256_r256_n4_long']); V['L4N256T100'] = P(t, lambda x: at(x, 100), f1); V['L4N256T150'] = P(t, lambda x: at(x, 150), f1)
# ---- six dimensions
for N in (32, 64, 128):
    for r in (16, 32, 64):
        if N == 128 and r != 32: continue
        V[f'S6N{N}R{r}'] = P(lr(3, N, r), peak, comma)
for r in (16, 32, 64): V[f'E6N32R{r}'] = pct(err(3, 32, r))
V['GRID6S'] = comma(peak('ts_obl_d3_spec_N32_dt05')) if fin('ts_obl_d3_spec_N32_dt05') else '??'
V['T6N64R32'] = f"{TIM['dlra_d3_N64_r32_n4']['sec']:.2f}"; V['T6N64R64'] = f"{TIM['dlra_d3_N64_r64_n4']['sec']:.1f}"; V['T6N128R32'] = f"{TIM['dlra_d3_N128_r32_n4']['sec']:.1f}"; V['G6N128R32'] = f"{TIM['dlra_d3_N128_r32_n4']['peak_GB']:.1f}"
V['T6N32R16'] = f"{TIM['dlra_d3_N32_r16_n4']['sec']:.2f}"
for r in (64, 128):
    t = first([f'ts_obl_d3_dlra_N64_r{r}_n4_long']); V[f'L6R{r}T100'] = P(t, lambda x: at(x, 100), comma); V[f'L6R{r}OB'] = P(t, lambda x: obl(x, 100), sci)
# Landau damping: rate from the peaks of the electric energy in 1 <= t <= 20 and 1 <= t <= 30, as in figs/fig_knd.py
TH = json.load(open(f'{R}/summary.json'))['theory']['landau_k0.5']['gamma']
def rate_err(tag, win):
    d = run(tag); t = np.array([s['t'] for s in d['steps']]); ee = np.array([s['ee'] for s in d['steps']]); ly = np.log(np.maximum(ee, 1e-300)); pk = []
    for i in range(1, len(ee)-1):
        if ly[i] > ly[i-1] and ly[i] >= ly[i+1]:
            a_ = 0.5*(ly[i-1] - 2*ly[i] + ly[i+1]); b_ = 0.5*(ly[i+1] - ly[i-1]); pk.append((t[i] - b_/(2*a_)*(t[1]-t[0]), ly[i] - b_*b_/(4*a_)) if a_ < 0 else (t[i], ly[i]))
    pk = np.array([q for q in pk if win[0] <= q[0] <= win[1]]); return 100*abs(np.polyfit(pk[:, 0], pk[:, 1], 1)[0]/2/TH - 1)
for N in (32, 64, 128):
    t = first([f'lin_sum_d3_dlra_N{N}_r16_n4']); V[f'LD{N}A'] = P(t, lambda x: rate_err(x, (1, 20)), lambda v: f'{v:.2f}'); V[f'LD{N}B'] = P(t, lambda x: rate_err(x, (1, 30)), lambda v: f'{v:.2f}')
# ---- direct solution of the dye equation against the pull-back grid computation
DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results/dye_base')
def direct(N, M, j, key='rel_l2'):
    f = f'{DB}/direct_N{N}_M{M}.json'
    if not os.path.exists(f): miss.append(f'direct N{N}'); return float('nan')
    s = [x for x in json.load(open(f))['steps'] if x['step'] == j and 'pullback' in x]
    if not s: miss.append(f'direct N{N} step {j}'); return float('nan')
    return s[0]['pullback'][key]
for N in (1024, 2048, 4096):
    for j in (4, 8, 12, 16): V[f'DIR{N}S{j}'] = pct(100*direct(N, 2*N, j))
    V[f'DIR{N}SH'] = f"{direct(N, 2*N, 16, 'front_shift_cells'):.2f}"
V['DIR1024M4'] = pct(100*direct(1024, 4096, 16)); V['DIRMAX'] = pct(max(100*direct(N, 2*N, 16) for N in (1024, 2048, 4096)))
# ---- difference from the Fourier grid on the stored (x_1, v_1) plane at time 50, 128^4 points
def slice_err(tag, ref='ts_obl_d2_spec_N128_long', s=250):
    a = np.load(f'{R}/slices/{tag}_s{s}_xv.npy').astype(float); b = np.load(f'{R}/slices/{ref}_s{s}_xv.npy').astype(float); return 100*np.linalg.norm(a - b)/np.linalg.norm(b)
V['SL4TTC'] = f"{slice_err('ts_obl_d2_pairs_N128_r128_cubic_long'):.0f}"; V['SL4TTM'] = f"{slice_err('ts_obl_d2_pairs_N128_r128_long'):.0f}"; V['SL4LR'] = f"{slice_err('ts_obl_d2_dlra_N128_r128_n4_long'):.0f}"
# ---- the dye comparisons on the two further test flows
def dyeb(N, sfx): return json.load(open(f'{DB}/dyebase_N{N}{sfx}.json'))['steps'][16]
for i, sfx in ((1, '_f2001'), (2, '_f2002')):
    V[f'MAPF{i}'] = pct(100*dyeb(16384, sfx)['maps']['rel_l2']); st = dyeb(4096, sfx)['storage']
    V[f'WF{i}A'] = f"{st['0.03']['tt_svd']/min(st['0.03']['wavelet_db2'], st['0.03']['wavelet_db4']):.0f}"; V[f'WF{i}B'] = f"{st['0.01']['tt_svd']/min(st['0.01']['wavelet_db2'], st['0.01']['wavelet_db4']):.0f}"
    f = f'{DB}/direct_N4096_M8192{sfx}.json'; s_ = [x for x in json.load(open(f))['steps'] if x['step'] == 16][0]; V[f'DIRF{i}'] = pct(100*s_['pullback']['rel_l2'])
V['DIRMAX'] = pct(max([100*direct(N, 2*N, 16) for N in (1024, 2048, 4096)] + [float(V['DIRF1']), float(V['DIRF2'])]))
# ---- values used in the main text
V['DLRA4S'] = V['S4N128R128']; V['DLRA4T'] = V['T4N128R128']; V['DLRA6E'] = V['S6N64R32']; V['DLRA6T'] = V['T6N64R32']; V['DLRA6N'] = '16.8'; V['DLRASUB'] = 'four'
json.dump(V, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results/paper_values_1227.json'), 'w'), indent=1)
print('missing:', sorted(set(miss)))
for k, v in V.items(): print(f'{k:16s} {v}')
