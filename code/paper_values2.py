"""Every number of the review-round runs (12-27) that the paper quotes, computed from the result files.
Writes results/paper_values_1227b.json; the text of the paper is filled from it. Sections: rule (b2d_rule.py), dye end to end
(dye_e2e.py), equal cost (b2d_equalcost.py), dye through its mixing time (dye_long.py), control of the cross forms
(mixing.py --over), field histories in phase space (knd_replay.py, replay_analyze.py)."""
import json, math, os, sys, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'); J = lambda n: json.load(open(f'{R}/{n}')) if os.path.exists(f'{R}/{n}') else None
V = {}; m = lambda x: float(np.mean(x))
def sig(x, n=2):
    return float(f'{x:.{n}g}')
def pct(x, n=2):
    """percentage with n significant digits, as a string without trailing zeros beyond the precision"""
    s = f'{100*x:.{n}g}'; return s if 'e' not in s else f'{100*x:.0f}'

# ---------------- the displacement rule
D = J('rule/rule2.json'); rows = []
for test, o in D.items():
    for st, r in o['runs'].items():
        fl, kw = m(r['floor']), m(r['kw'])
        for k, v in r.items():
            if not isinstance(v, dict) or 'err' not in v: continue
            Nc = int(k[6:-1]) if k.startswith('coarse') else None; e, dl = m(v['err']), m(v['delta'])
            rows.append(dict(test=test, tau=r['tau'], model=k, Nc=Nc, err=e, floor=fl, delta=dl, kw=kw, ug=m(r['ugt'][str(Nc)]) if Nc else None, urms=m(r['urms']), ex=math.sqrt(max(e*e - fl*fl, 0.0)), lin=m(v['lin'])))
sol = [q for q in rows if q['Nc'] and q['ex'] > 2*q['floor']]; rat = np.array([q['delta']/(q['tau']*q['ug']) for q in sol]); al = np.array([q['ex']/(q['delta']*q['kw']) for q in sol])
V['RNCASE'] = len(sol); V['RNALL'] = len([q for q in rows if q['Nc']]); V['RDMED'] = f'{np.median(rat):.2f}'; V['RDLO'] = f'{np.percentile(rat, 25):.2f}'; V['RDHI'] = f'{np.percentile(rat, 75):.2f}'
V['RDMIN'] = f'{rat.min():.2f}'; V['RDMAX'] = f'{rat.max():.2f}'; V['RD90'] = f'{np.percentile(rat, 90):.2f}'; V['RCMED'] = f'{np.median(al):.2f}'; V['RCLO'] = f'{np.percentile(al, 25):.2f}'; V['RCHI'] = f'{np.percentile(al, 75):.2f}'
V['RDSPREAD'] = f'{100*max(np.percentile(rat, 75) - 1, 1 - np.percentile(rat, 25)):.0f}'       # half of the cases lie within this many per cent of one
short = [q for q in sol if q['tau'] <= 0.5 + 1e-9]; rs = np.array([q['delta']/(q['tau']*q['ug']) for q in short]); V['RNSHORT'] = len(short); V['RSMIN'] = f'{rs.min():.2f}'; V['RSMAX'] = f'{rs.max():.2f}'
for tau, key in ((1.0, 'RT1MAX'), (2.0, 'RT2MAX')): V[key] = f"{max(q['delta']/(q['tau']*q['ug']) for q in sol if abs(q['tau'] - tau) < 1e-9):.1f}"; V[key.replace('MAX', 'MIN')] = f"{min(q['delta']/(q['tau']*q['ug']) for q in sol if abs(q['tau'] - tau) < 1e-9):.2f}"
small = np.array([q['ex']/(q['delta']*q['kw']) for q in sol if q['ex'] < 0.10]); V['RASMALLN'] = len(small); V['RASMIN'] = f'{small.min():.2f}'; V['RASMAX'] = f'{small.max():.2f}'; V['RASMED'] = f'{np.median(small):.2f}'; V['RABIGMIN'] = f"{min(q['ex']/(q['delta']*q['kw']) for q in sol if q['ex'] >= 0.10):.2f}"
get = lambda test, tau, model: next(q for q in rows if q['test'] == test and abs(q['tau'] - tau) < 1e-9 and q['model'] == model)
V['FLOOR256'] = pct(get('N256_kp6', 0.5, 'coarse64p')['floor']); V['OP256N'] = pct(get('N256_kp6', 0.5, 'operator')['err']); V['SOL256N'] = pct(get('N256_kp6', 0.5, 'coarse64p')['err'])
q = get('N1024_kp6', 0.5, 'coarse64p'); V['UGT64'] = pct(q['ug']/q['urms']); q = get('N1024_kp6', 0.5, 'coarse128p'); V['UGT128'] = pct(q['ug']/q['urms'])
q = get('N1024_kp24', 0.5, 'coarse64p'); V['UGT64K24'] = pct(q['ug']/q['urms'])
for kp in (6, 12, 24):
    V[f'OPK{kp}'] = pct(get(f'N1024_kp{kp}', 0.5, 'operator')['err']); V[f'SOLK{kp}'] = pct(get(f'N1024_kp{kp}', 0.5, 'coarse64p')['err']); V[f'SOL128K{kp}'] = pct(get(f'N1024_kp{kp}', 0.5, 'coarse128p')['err']); V[f'FRZK{kp}'] = pct(get(f'N1024_kp{kp}', 0.5, 'frozen')['err'])
dr = [get(t, 0.5, 'operator')['delta']/get(t, 0.5, 'coarse64p')['delta'] for t in ('N256_kp6', 'N1024_kp6')]; V['OPDRLO'] = f'{min(dr):.1f}'; V['OPDRHI'] = f'{max(dr):.1f}'; V['OPDR'] = f'{min(dr):.0f} to {max(dr):.1f}'
fr = [get(t, 0.5, 'frozen')['delta']/get(t, 0.5, 'coarse64p')['delta'] for t in ('N1024_kp6', 'N1024_kp12', 'N1024_kp24')]; V['FRZDRLO'] = f'{min(fr):.1f}'; V['FRZDRHI'] = f'{max(fr):.1f}'
fa = [q['ex']/(q['delta']*q['kw']) for q in rows if q['model'] == 'frozen']; V['FRZALO'] = f'{min(fa):.2f}'; V['FRZAHI'] = f'{max(fa):.2f}'
V['OPALPHA'] = f"{np.median([q['ex']/(q['delta']*q['kw']) for q in rows if q['model'] == 'operator']):.2f}"
la = lambda model: [q['lin']/(q['delta']*q['kw']) for q in rows if q['model'] == model and abs(q['tau'] - 0.5) < 1e-9]            # share of the displacement along the gradient of the vorticity, weighted by the gradient
V['OPLINLO'], V['OPLINHI'] = f"{min(la('operator')):.2f}", f"{max(la('operator')):.2f}"; V['SOLLINLO'], V['SOLLINHI'] = f"{min(la('coarse64p')):.2f}", f"{max(la('coarse64p')):.2f}"
ov = lambda model: [q['lin']/q['ex'] for q in rows if q['model'] == model and abs(q['tau'] - 0.5) < 1e-9 and q['ex'] > 0]            # first-order estimate over the measured added error
V['OPOVLO'], V['OPOVHI'] = f"{min(ov('operator')):.1f}", f"{max(ov('operator')):.1f}"; V['SOLOVLO'], V['SOLOVHI'] = f"{min(ov('coarse64p')):.1f}", f"{max(ov('coarse64p')):.1f}"
_un = [a_/b_ for a_, b_ in zip(ov('operator'), ov('coarse64p'))]; V['OPUNEXLO'], V['OPUNEXHI'] = f'{min(_un):.1f}', f'{max(_un):.1f}'
lin = np.array([math.sqrt(q['floor']**2 + q['lin']**2)/q['err'] for q in sol]); V['RLINMED'] = f'{np.median(lin):.2f}'; V['RLINLO'] = f'{np.percentile(lin, 25):.2f}'; V['RLINHI'] = f'{np.percentile(lin, 75):.2f}'

# ---------------- the rule on every combination that was run (b2d_rule.py, tag rule4), with criteria fixed before the outcome:
# the grid leaves out at least 1% of the root-mean-square velocity, and the step is at most 0.6 turnover times (step times r.m.s. vorticity)
D4 = J('rule/rule4.json')
if D4:
    r4 = []; KP = {'N256_kp6': 6, 'N1024_kp6': 6, 'N1024_kp12': 12, 'N1024_kp24': 24, 'N1024_s53': 6, 'N512_kolmo': 4}
    for test, o in D4.items():
        for st, r in o['runs'].items():
            fl, kw, wr, ur = m(r['floor']), m(r['kw']), m(r['wrms']), m(r['urms'])
            for Nc in (16, 32, 64, 128, 256):
                k = f'coarse{Nc}p'
                if k not in r or Nc >= o['N']: continue
                e, dl, ug, ue = m(r[k]['err']), m(r[k]['delta']), m(r['ugt'][str(Nc)]), m(r['uest'][str(Nc)])
                r4.append(dict(test=test, tau=r['tau'], tw=r['tau']*wr, Nc=Nc, err=e, floor=fl, delta=dl, kw=kw, ug=ug, frac=ug/ur, est=ue/ug, rat=dl/(r['tau']*ug), forced=r['forced'], ex=math.sqrt(max(e*e - fl*fl, 0.0))))
    rng = lambda sel, key='rat': (min(q[key] for q in sel), max(q[key] for q in sel), float(np.median([q[key] for q in sel])), len(sel))
    V['R4ALL'] = len(r4); A = [q for q in r4 if q['frac'] >= 0.01]; S = [q for q in A if q['tw'] <= 0.6]; lo, hi, med, n = rng(S); V['R4N'] = n; V['R4MIN'] = f'{lo:.2f}'; V['R4MAX'] = f'{hi:.2f}'; V['R4MED'] = f'{med:.2f}'
    V['R4GEN'] = len(A); V['R4LTN'] = len(r4) - len(A); V['R4LONGN'] = len([q for q in A if q['tw'] > 1.2]); V['R4LTLONGN'] = len([q for q in r4 if q['frac'] < 0.01 and q['tw'] > 0.6])
    lo, hi, med, n = rng([q for q in A if 0.6 < q['tw'] <= 1.2]); V['R4ONEN'] = n; V['R4ONEMIN'] = f'{lo:.2f}'; V['R4ONEMAX'] = f'{hi:.2f}'
    lo, hi, med, n = rng([q for q in A if q['tw'] > 1.2 and not q['forced']]); V['R4TWON'] = n; V['R4TWOMAX'] = f'{hi:.1f}'; V['R4TWOMED'] = f'{med:.2f}'
    lo, hi, med, n = rng([q for q in A if q['tw'] > 1.2 and q['forced']]); V['R4FLONGMAX'] = f'{hi:.1f}'; V['R4FLONGTW'] = f"{max(q['tw'] for q in A if q['forced']):.1f}"
    lo, hi, med, n = rng([q for q in r4 if 0.001 <= q['frac'] < 0.01 and q['tw'] <= 0.6]); V['R4SMALLN'] = n; V['R4SMALLMIN'] = f'{lo:.2f}'; V['R4SMALLMAX'] = f'{hi:.1f}'; V['R4SMALLMED'] = f'{med:.2f}'
    V['R4TINYN'] = len([q for q in r4 if q['frac'] < 0.001 and q['tw'] <= 0.6])
    lo, hi, med, n = rng([q for q in S if q['test'] == 'N1024_s53']); V['R4S53N'] = n; V['R4S53MIN'] = f'{lo:.3f}'; V['R4S53MAX'] = f'{hi:.3f}'
    g4 = lambda test, tau, Nc: next(q for q in r4 if q['test'] == test and abs(q['tau'] - tau) < 1e-9 and q['Nc'] == Nc)
    V['S53UGT64'] = pct(g4('N1024_s53', 0.5, 64)['frac']); V['S53UGT256'] = pct(g4('N1024_s53', 0.5, 256)['frac']); V['S53ERR64'] = pct(g4('N1024_s53', 0.5, 64)['err']); V['S53ERR256'] = pct(g4('N1024_s53', 0.5, 256)['err'])
    lo, hi, med, n = rng([q for q in S if q['forced']]); V['R4KOLN'] = n; V['R4KOLMIN'] = f'{lo:.2f}'; V['R4KOLMAX'] = f'{hi:.2f}'
    lo, hi, med, n = rng([q for q in A if q['forced'] and q['tw'] <= 1.2]); V['R4KOL1MIN'] = f'{lo:.2f}'; V['R4KOL1MAX'] = f'{hi:.2f}'
    B = [q for q in A if q['Nc']/2 >= 2*KP[q['test']]]; lo, hi, med, n = rng(B, 'est'); V['BLN'] = n; V['BLMIN'] = f'{lo:.2f}'; V['BLMAX'] = f'{hi:.1f}'; V['BLMED'] = f'{med:.2f}'
    B2 = [q for q in A if q['Nc']/2 < 2*KP[q['test']]]; V['BLBADN'] = len(B2); V['BLBADMAX'] = f"{max(q['est'] for q in B2):,.0f}"
    sol4 = [q for q in r4 if not q['forced'] and q['ex'] > 2*q['floor']]; a4 = np.array([q['ex']/(q['delta']*q['kw']) for q in sol4 if q['ex'] < 0.10]); V['R4AN'] = len(a4); V['R4AMED'] = f'{np.median(a4):.2f}'; V['R4AMIN'] = f'{a4.min():.2f}'; V['R4AMAX'] = f'{a4.max():.2f}'
    r_ = D4['N1024_kp6']['runs']['4']; f_ = (np.array(r_['ugt']['64'])/np.array(r_['urms'])).reshape(4, -1); V['UGT64T2'] = pct(f_[:, 4].mean()); V['UGT64T0'] = pct(f_[:, 0].mean()); V['UGT64T35'] = pct(f_[:, -1].mean())          # start frames at times 0, 0.5, ..., 3.5
    Q_ = J('rule/eq_N1024_alone.json')
    if Q_ and 'trunc' in Q_: V['WTR64T2'] = pct(float(np.mean(Q_['trunc']['64'], 0)[1]))               # truth truncated to 64 x 64 at frames 1, 4, 16, times 0.5, 2 and 8
    # spread over single cases (one flow, one start time) inside the combinations that meet the two criteria, and the combinations of the two flows that were added after the criteria were set
    cas, casf = [], []
    for test, o in D4.items():
        for st, r in o['runs'].items():
            wr = m(r['wrms']); ur = np.array(r['urms'])
            for Nc in (16, 32, 64, 128, 256):
                k = f'coarse{Nc}p'
                if k not in r or Nc >= o['N']: continue
                ug = np.array(r['ugt'][str(Nc)])
                if m(ug)/m(ur) >= 0.01 and r['tau']*wr <= 0.6: cas.append(np.array(r[k]['delta'])/(r['tau']*ug)); casf.append(ug/ur)
    cas, casf = np.concatenate(cas), np.concatenate(casf); own = cas[casf >= 0.01]
    V['R4CASEN'] = f'{own.size:,}'; V['R4CASEALLN'] = f'{cas.size:,}'; V['R4CASEMIN'] = f'{own.min():.2f}'; V['R4CASEMAX'] = f'{own.max():.2f}'; V['R4CASE90LO'], V['R4CASE90HI'] = (f'{x:.2f}' for x in np.percentile(own, [5, 95])); V['R4CASELOWMAX'] = f'{cas[casf < 0.01].max():.1f}'; V['R4CASELOWN'] = int((casf < 0.01).sum())
    new_ = [q for q in S if q['test'] in ('N1024_s53', 'N512_kolmo')]; V['R4NEWN'] = len(new_); V['R4NEWMIN'] = f"{min(q['rat'] for q in new_):.2f}"; V['R4NEWMAX'] = f"{max(q['rat'] for q in new_):.2f}"; V['R4TWMAX'] = f"{max(q['tw'] for q in S):.2f}"
    one_ = [q for q in A if 0.6 < q['tw'] <= 1.2]; V['R4ONETWLO'] = f"{min(q['tw'] for q in one_):.1f}"; V['R4ONETWHI'] = f"{max(q['tw'] for q in one_):.1f}"
    # reference accuracy: the solver on the grid of the simulation itself
    V['REFDELTA'] = '%.0e' % g4('N1024_kp6', 0.5, 256)['delta']

# ---------------- the rule on a sharp field: one step of the dye on three grids (dye_onestep.py)
dy = []
for n_ in (1024, 4096, 16384):
    o = J(f'e2e/one_N{n_}.json')
    for rr in (o['res'] if o else []):
        for k, v in rr['models'].items(): dy.append(dict(N=n_, model=k, x=v['delta']*rr['kc'], y=v['err'], kc=rr['kc'], al=v['err']/(v['delta']*rr['kc'])))
if dy:
    sd = [q for q in dy if q['model'].startswith('coarse') and q['y'] < 0.10]; V['DYAN'] = len(sd); V['DYAMED'] = f"{np.median([q['al'] for q in sd]):.2f}"; V['DYAMIN'] = f"{min(q['al'] for q in sd):.2f}"; V['DYAMAX'] = f"{max(q['al'] for q in sd):.2f}"
    V['DYKCLO'] = f"{min(q['kc'] for q in dy):.0f}"; V['DYKCHI'] = f"{max(q['kc'] for q in dy):.0f}"
    for n_, key in ((1024, 'DY1'), (4096, 'DY2'), (16384, 'DY3')):
        e = [q['y'] for q in dy if q['N'] == n_ and q['model'] == 'coarse64p']; V[key + 'LO'] = pct(min(e)); V[key + 'HI'] = pct(max(e))
    oa = [q['al'] for q in dy if q['model'] == 'operator']; V['DYOPALO'] = f'{min(oa):.2f}'; V['DYOPAHI'] = f'{max(oa):.2f}'

# ---------------- displacement of the composed map over a rollout (b2d_rollmap.py, tag rollmap2: the unresolved velocity of a step is the mean of its two ends,
# as in the one-step test; the criterion of 1% is applied to every step of the rollout)
RM = J('rule/rollmap2.json')
def rm_pairs(RM):
    out = []
    for test, o in RM.items():
        ur = np.mean(np.array(o['urms_frames']), 0)
        for Nc in (32, 64, 128, 256):
            k = f'coarse{Nc}p'
            if k not in o['runs']: continue
            ug = np.mean(np.array(o['ug_frames'][str(Nc)]), 0); fr = 0.5*(ug[:-1] + ug[1:])/(0.5*(ur[:-1] + ur[1:])); s1 = np.mean(np.array(o['sum1'][str(Nc)]), 0)
            out.append(dict(test=test, Nc=Nc, frac=fr, ok=bool(fr.min() >= 0.01), tf=np.mean(np.array(o['runs'][k]['delta_tf']), 0)/s1, free=np.mean(np.array(o['runs'][k]['delta']), 0)/s1, s1=s1, d=np.mean(np.array(o['runs'][k]['delta']), 0)))
    return out
if RM:
    P = rm_pairs(RM); ok = [p for p in P if p['ok']]; tfs = np.array([p['tf'] for p in ok]); frs = np.array([p['free'] for p in ok]); V['RMN'] = len(ok)
    V['RMTFMIN'] = f'{tfs.min():.1f}'; V['RMTFMAX'] = f'{tfs.max():.1f}'; V['RMTFMED'] = f'{np.median(tfs):.2f}'; V['RMTF1MIN'] = f'{tfs[:, 0].min():.2f}'; V['RMTF1MAX'] = f'{tfs[:, 0].max():.2f}'
    V['RMFR8MIN'] = f'{frs[:, :8].min():.1f}'; V['RMFR8MAX'] = f'{frs[:, :8].max():.1f}'; V['RMFR16MIN'] = f'{frs[:, 15].min():.1f}'; V['RMFR16MAX'] = f'{frs[:, 15].max():.1f}'; V['RMFR16MED'] = f'{np.median(frs[:, 15]):.1f}'
    g = lambda test, Nc: next(p for p in P if p['test'] == test and p['Nc'] == Nc); p64, p128 = g('N256_kp6', 64), g('N256_kp6', 128)
    V['RMSUM64BOX'] = r'$%.1f\times10^{-3}$' % (p64['s1'][-1]/(2*math.pi)*1e3); V['RMFREE64'] = f"{p64['free'][-1]:.0f}"; V['RMD64BOX'] = r'$%.1f\times10^{-3}$' % (p64['d'][-1]/(2*math.pi)*1e3); V['RMD128BOX'] = r'$%.1f\times10^{-3}$' % (p128['d'][-1]/(2*math.pi)*1e3)
    V['RM64FRACLO'] = pct(p64['frac'].min()); V['RM64FRACHI'] = pct(p64['frac'].max()); V['RM64FRAC'] = pct(float(np.mean(p64['frac'])))
    E_ = {n_: J(f'e2e/e2e_N{n_}.json') for n_ in (1024, 4096, 16384)}
    if all(E_.values()): V['RMFRONTFRAC'] = f"{np.mean([E_[n_]['steps'][-1]['coarse64']['shift_box'] for n_ in E_])*2*math.pi/p64['s1'][-1]:.1f}"
    q = g('N1024_kp6', 64); V['RMK6START'] = pct(q['frac'][0]); V['RMK6TF1'] = f"{q['tf'][0]:.1f}"
    s2 = np.array([np.mean(np.array(RM[p['test']]['sum2'][str(p['Nc'])]), 0)[-1]/p['s1'][-1] for p in ok]); V['RMRSS'] = f'{1/np.median(s2):.0f}'

D3 = J('rule/rule3.json')
if D3 and all(f'N1024_kp{k}' in D3 and '4' in D3[f'N1024_kp{k}']['runs'] for k in (6, 12, 24)):
    for kp in (6, 12, 24):
        r = D3[f'N1024_kp{kp}']['runs']['4']; V[f'EXK{kp}'] = pct(m(r['extrap']['err'])); V[f'EXSOLK{kp}'] = pct(m(r['coarse64p']['err'])); V[f'EXFRZK{kp}'] = pct(m(r['frozen']['err']))
    r = D3['N1024_kp6']['runs']; V['EXQ'] = pct(m(r['2']['extrap']['err'])); V['EXQSOL'] = pct(m(r['2']['coarse64p']['err'])); V['EXQFRZ'] = pct(m(r['2']['frozen']['err']))

# ---------------- dye end to end
E = {n: J(f'e2e/e2e_N{n}.json') for n in (1024, 4096, 16384)}
if all(E.values()):
    for key, tag in (('coarse64', 'SOL'), ('operator', 'OP'), ('frozen', 'FRZ')):
        c = [E[n]['steps'][-1][key]['shift_cells'] for n in E]; b = [E[n]['steps'][-1][key]['shift_box'] for n in E]
        for i, x in enumerate(c): V[f'{tag}C{i+1}'] = f'{x:.1f}' if x < 10 else f'{x:.0f}'
        V[f'{tag}BOXLO'], V[f'{tag}BOXHI'] = f'{min(b)*1e4:.1f}', f'{max(b)*1e4:.1f}'; V[f'{tag}CC'] = f'{np.mean(b)*64:.2f}'; V[f'{tag}L2'] = [pct(E[n]['steps'][-1][key]['rel_l2']) for n in E]
    V['OPSOL'] = f"{np.mean([E[n]['steps'][-1]['operator']['shift_cells']/E[n]['steps'][-1]['coarse64']['shift_cells'] for n in E]):.1f}"
    for s in (2001, 2002):
        e = J(f'e2e/e2e_N4096_f{s}.json')
        if e: V[f'E2E_F{s}'] = {k: round(e['steps'][-1][k]['shift_cells'], 2) for k in ('operator', 'coarse64', 'frozen')}
    if 'tv' in E[4096]['steps'][-1]['operator']:
        V['TVOP'] = [f"{100*(E[n]['steps'][-1]['operator']['tv']/E[n]['steps'][-1]['tv'] - 1):+.1f}" for n in E]; V['TVSOL'] = [f"{100*(E[n]['steps'][-1]['coarse64']['tv']/E[n]['steps'][-1]['tv'] - 1):+.1f}" for n in E]

if all(E.values()):
    V['SOLBOX'] = r'$%s\times10^{-4}$' % f"{np.mean([E[n]['steps'][-1]['coarse64']['shift_box'] for n in E])*1e4:.0f}"; V['OPBOX'] = r'$%s\times10^{-4}$' % f"{np.mean([E[n]['steps'][-1]['operator']['shift_box'] for n in E])*1e4:.1f}"
    for tag in ('SOL', 'OP'):
        for i, c in enumerate('ABC'): V[f'{tag}L2{c}'] = V[f'{tag}L2'][i]
    f1, f2 = V.get('E2E_F2001'), V.get('E2E_F2002')
    if f1 and f2: V['E2EOP'] = f"{f1['operator']:.1f} and {f2['operator']:.1f}"; V['E2ESOL'] = f"{f1['coarse64']:.1f} and {f2['coarse64']:.1f}"
    if f1 and f2: V['E2EA'] = f"{f1['operator']:.1f} and {f2['operator']:.1f} cells and the solver {f1['coarse64']:.1f} and {f2['coarse64']:.1f}"
    if 'tv' in E[4096]['steps'][-1]['operator']:
        V['TVMAX'] = f"{max(abs(E[n]['steps'][-1][k]['tv']/E[n]['steps'][-1]['tv'] - 1) for n in E for k in ('operator', 'coarse64'))*100:.1f}"; V['TVFRZ'] = f"{max(abs(E[n]['steps'][-1]['frozen']['tv']/E[n]['steps'][-1]['tv'] - 1) for n in E)*100:.0f}"

# ---------------- free rollouts of the dye for 40 time units (dye_e2e.py --steps 80)
EL = J('e2e/e2elong_N4096.json')
if EL:
    st_ = {x['step']: x for x in EL['steps']}
    for key, tag in (('coarse64p', 'EL64'), ('coarse128p', 'EL128'), ('operator', 'ELOP')):
        for n_ in (16, 32, 80): V[f'{tag}T{n_//2}'] = f"{1e4*st_[n_][key]['shift_box']:.1f}"; V[f'{tag}L2T{n_//2}'] = pct(st_[n_][key]['rel_l2']) if st_[n_][key]['rel_l2'] < 1 else f"{100*st_[n_][key]['rel_l2']:.0f}"
        V[f'{tag}TV'] = f"{max(abs(x[key]['tv']/x['tv'] - 1) for x in EL['steps'][1:])*100:.1f}"; V[f'{tag}VAR'] = f"{max(abs(x[key]['var']/x['var'] - 1) for x in EL['steps'][1:])*100:.1f}"
    V['ELW64T40'] = pct(st_[80]['coarse64p']['w_err']); V['ELW128T40'] = pct(st_[80]['coarse128p']['w_err']); V['ELWOPT40'] = pct(st_[80]['operator']['w_err'])

# ---------------- equal cost
for N in (1024, 4096):
    Q = J(f'rule/eq_N{N}_alone4.json') or J(f'rule/eq_N{N}_alone.json') or J(f'rule/eq_N{N}.json')
    if not Q: continue
    V[f'EQ{N}'] = dict(map={k: (round(m(r['sec']), 3), round(100*m(np.array(r['err'])[:, -1]), 2), round(100*m(np.array(r['err'])[:, 0]), 3)) for k, r in Q['map'].items()},
                        direct={k: (round(m(r['sec']), 3), round(100*m(np.array(r['err'])[:, -1]), 2)) for k, r in Q['direct'].items()}, trunc={k: [round(100*x, 2) for x in np.mean(v, 0)] for k, v in Q.get('trunc', {}).items()})
    if N == 1024 and 'trunc' in Q: V['WTR64'] = f"{100*np.mean(Q['trunc']['64'], 0)[-1]:.0f}"; V['WTR128'] = f"{100*np.mean(Q['trunc']['128'], 0)[-1]:.0f}"

Q = J('rule/eq_N4096_alone4.json') or J('rule/eq_N4096_alone.json')
if Q:
    tm = lambda r: (f"{m(r['sec']):.0f}" if m(r['sec']) >= 10 else (f"{m(r['sec']):.1f}" if m(r['sec']) >= 1 else f"{m(r['sec']):.2f}")); pc2 = lambda x: (f'{100*x:.0f}' if 100*x >= 10 else f'{100*x:.1f}'); er = lambda r: pc2(m(np.array(r['err'])[:, -1]))
    for Nc in (64, 128, 256, 512):
        if f'coarse{Nc}p' in Q['map']: V[f'EQM{Nc}T'] = tm(Q['map'][f'coarse{Nc}p']); V[f'EQM{Nc}E'] = er(Q['map'][f'coarse{Nc}p']); V[f'EQM{Nc}LP'] = pct(m(np.array(Q['map'][f'coarse{Nc}p']['err_lp'])[:, -1]))
    if 'operator' in Q['map']: V['EQOPT'] = tm(Q['map']['operator']); V['EQOPE'] = er(Q['map']['operator'])
    for Nd in (128, 256, 512, 1024, 2048):
        ks = [k for k in Q['direct'] if k.startswith(f'{Nd}_')]
        if ks: b = min(ks, key=lambda k: m(np.array(Q['direct'][k]['err'])[:, -1])); V[f'EQD{Nd}T'] = tm(Q['direct'][b]); V[f'EQD{Nd}E'] = er(Q['direct'][b]); V[f'EQD{Nd}K'] = b.split('_')[1]; V[f'EQD{Nd}LP'] = pct(m(np.array(Q['direct'][b]['err_lp'])[:, -1]))
    # time that a direct solver would need for the error of the 256 x 256 map, by interpolation in the logarithms between the two grids that bracket it (best variant of each)
    def best(Nd): ks = [k for k in Q['direct'] if k.startswith(f'{Nd}_')]; b = min(ks, key=lambda k: m(np.array(Q['direct'][k]['err'])[:, -1])); return m(Q['direct'][b]['sec']), m(np.array(Q['direct'][b]['err'])[:, -1])
    (t1, e1), (t2, e2) = best(1024), best(2048); em = m(np.array(Q['map']['coarse256p']['err'])[:, -1]); tm_ = m(Q['map']['coarse256p']['sec'])
    if e2 < em < e1: td = t1*(t2/t1)**(math.log(e1/em)/math.log(e1/e2)); V['EQEQT'] = f'{td:.0f}'; V['EQEQRATIO'] = f'{td/tm_:.0f}'
    V['EQEQTIMERATIO'] = f"{best(1024)[1]/m(np.array(Q['map']['coarse128p']['err'])[:, -1]):.1f}"
    V['EQNTRAJ'] = Q['ntraj']; V['EQNFLOW'] = {2: 'two', 4: 'four'}.get(Q['ntraj'], str(Q['ntraj']))
    for Nc in (64, 128, 256, 512):
        r = Q['map'].get(f'coarse{Nc}p')
        if r and 'sec_map' in r: V[f'EQM{Nc}SUP'] = f"{m(r['sec_map']):.1f}"; V[f'EQM{Nc}PB'] = f"{m(r['sec']) - m(r['sec_map']):.2f}"; V[f'EQM{Nc}SD'] = f"{100*np.std(np.array(r['err'])[:, -1]):.2f}"
        r4_ = Q['map'].get(f'coarse{Nc}pK4')
        if r4_: V[f'EQK4M{Nc}T'] = tm(r4_); V[f'EQK4M{Nc}E'] = er(r4_)
    r = Q['map'].get('operator')
    if r and 'sec_map' in r: V['EQOPSUP'] = f"{m(r['sec_map']):.2f}"; V['EQOPPB'] = f"{m(r['sec']) - m(r['sec_map']):.2f}"
    for Nd in (128, 256, 512, 1024, 2048):
        for kind in ('nu', 'damp', 'nugrid'):
            r = Q['direct'].get(f'{Nd}_{kind}')
            if r: V[f'EQD{Nd}{kind.upper()}E'] = er(r)

Q1 = J('rule/eq_N1024_alone4.json')
if Q1:
    for Nc in (64, 128, 256):
        r = Q1['map'][f'coarse{Nc}p']; V[f'EQ1M{Nc}T'] = tm(r); V[f'EQ1M{Nc}E'] = er(r)
    V['EQ1OPT'] = tm(Q1['map']['operator']); V['EQ1OPE'] = er(Q1['map']['operator'])
    for Nd in (64, 128, 256, 512):
        ks = [k for k in Q1['direct'] if k.startswith(f'{Nd}_')]; b = min(ks, key=lambda k: m(np.array(Q1['direct'][k]['err'])[:, -1])); V[f'EQ1D{Nd}T'] = tm(Q1['direct'][b]); V[f'EQ1D{Nd}E'] = er(Q1['direct'][b]); V[f'EQ1D{Nd}K'] = b.split('_')[1]

# ---------------- control of the cross-interpolation forms (mixing.py --over, analyze_mix.py)
CM = J('stab/mix_compare.json')
if CM:
    cases = [(1024, 32), (1024, 64), (1024, 96), (1024, 128), (2048, 48), (2048, 64), (2048, 96), (2048, 128), (4096, 64), (4096, 96), (4096, 128)]
    def val(N, c, k):
        r = CM.get(f'st_N{N}_c{c}_{k}|lag_dense_N{N}', {}).get('16'); return None if r is None else r['rel_l2']
    for k, tag in (('o1.0', 'ST10'), ('o1.5', 'ST15'), ('o2.0', 'ST20'), ('sq', 'STSQ')):
        v = [val(N, c, k) for N, c in cases]; have = [x for x in v if x is not None]; V[tag + 'N'] = len(have); V[tag + 'DIV'] = sum(1 for x in have if not (x < 1.0))
        V[tag + 'VALS'] = [None if x is None else round(100*x, 2) for x in v]
    both = [(val(N, c, 'o1.5'), val(N, c, 'o2.0')) for N, c in cases]; both = [(a_, b_) for a_, b_ in both if a_ is not None and b_ is not None]
    if both: V['ST15OVER20'] = f'{np.median([a_/b_ for a_, b_ in both]):.2f}'
    st = [(val(N, c, 'sq'), val(N, c, 'o2.0')) for N, c in cases]; st = [(a_, b_) for a_, b_ in st if a_ is not None and b_ is not None and a_ < 1.0]
    V['STSQBETTER'] = sum(1 for a_, b_ in st if a_ < b_); V['STSQSTABLE'] = len(st)
    WORD = ['none', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven']
    for tag in ('ST10', 'ST15', 'ST20', 'STSQ'): V[tag + 'DIVW'] = WORD[V[tag + 'DIV']]

# ---------------- dye through its mixing time
L = {n: J(f'dye_long/long_N{n}.json') for n in (512, 1024, 2048, 4096)}
if all(L.values()):
    tt, wv, fr = [], [], []
    for n, d in L.items():
        for s in d['steps']:
            if 'storage' not in s: continue
            f = s['front_cells']; tt.append(s['storage']['0.03']['tt_svd']/f); wv.append(min(s['storage']['0.03'][k] for k in ('wavelet_haar', 'wavelet_db2', 'wavelet_db4'))/f); fr.append(f)
    V['TTFLO'], V['TTFHI'], V['TTFMED'] = f'{min(tt):.1f}', f'{max(tt):.1f}', f'{np.median(tt):.1f}'; V['WAVLO'], V['WAVHI'], V['WAVMED'] = f'{min(wv):.1f}', f'{max(wv):.1f}', f'{np.median(wv):.1f}'; V['FRONTSPAN'] = f'{max(fr)/min(fr):.0f}'
    for n, d in L.items():
        f = np.array([s['front_cells'] for s in d['steps']]); V[f'LONG{n}'] = dict(front0=round(float(f[0])), peak=round(float(f.max())), t_peak=0.5*int(f.argmax()), end=round(float(f[-1])), var_left=round(d['steps'][-1]['var_rel'], 2))
    s8 = next(s for s in L[4096]['steps'] if s['step'] == 16)['storage']['0.03']; V['WAVRATIO'] = f"{s8['tt_svd']/min(s8[k] for k in ('wavelet_haar', 'wavelet_db2', 'wavelet_db4')):.0f}"
    s40 = L[4096]['steps'][-1]['storage']['0.03']; V['WAVRATIO40'] = f"{s40['tt_svd']/min(s40[k] for k in ('wavelet_haar', 'wavelet_db2', 'wavelet_db4')):.1f}"

if all(L.values()):
    V['TTFN'] = len(tt)
    for n, d in L.items():
        q = V[f'LONG{n}']; V[f'LVAR{n}'] = f"{100*q['var_left']:.0f}"; V[f'LPK{n}'] = f"{q['peak']:,}"; V[f'LTP{n}'] = f"{q['t_peak']:.0f}"; V[f'LEND{n}'] = f"{q['end']:,}"; V[f'LDROP{n}'] = f"{100*(1 - q['end']/q['peak']):.0f}"
        s40 = d['steps'][-1]['storage']['0.03']; V[f'WAVR40_{n}'] = f"{s40['tt_svd']/min(s40[k] for k in ('wavelet_haar', 'wavelet_db2', 'wavelet_db4')):.1f}"
c = J('knd_d/ts_obl_d2_pairs_N256_r256_cubic_long.json')
if c: st_ = {round(x['t'], 1): x for x in c['steps']}; V['CUB256T100'] = f"{st_[100.0]['ee']:.0f}"; V['CUB256T148'] = f"{st_[148.0]['ee']:.1f}"; V['CUB256PAR'] = f"{max(x['params'] for x in c['steps'])/1e6:.1f}"
# ---------------- field histories in phase space (replay_analyze.py)
S = J('replay/summary.json')
if S:
    NAME = {'ts_obl_d2_spec_N32_dt05': 'G32D4', 'ts_obl_d2_spec_N64_dt05': 'G64D4', 'ts_obl_d2_spec_N128_dt05': 'G128D4', 'ts_obl_d2_spec_N64_dt025': 'G64HD4', 'ts_obl_d2_pairs_N128_r64': 'TTLD4', 'ts_obl_d2_pairs_N128_r128_cubic': 'TTC128D4', 'ts_obl_d2_pairs_N128_r64_cubic': 'TTC64D4',
            'ts_obl_d3_spec_N32_dt05': 'G32D6'}
    for N in (64, 128):
        for r in (8, 16, 32, 64, 128, 256): NAME[f'ts_obl_d2_dlra_N{N}_r{r}_n4'] = f'L{r}N{N}D4'
    for N in (32, 64):
        for r in (16, 32, 64, 128): NAME[f'ts_obl_d3_dlra_N{N}_r{r}_n4'] = f'L{r}N{N}D6'
    def p2(x): return f'{100*x:.1f}' if 100*x < 9.95 else f'{100*x:.0f}'
    def p3(x): return (f'{100*x:.2f}' if 100*x < 0.995 else p2(x))
    V['RPREF4'] = S['ref']['2']; V['RPREF6'] = S['ref']['3']
    for tag, row in S['runs'].items():
        if tag not in NAME: continue
        for t, q in row.items():
            if 'own' in q: V[f'{NAME[tag]}T{t}O'] = p2(q['own']); V[f'{NAME[tag]}T{t}L'] = p2(q['lost'])
            V[f'{NAME[tag]}T{t}R'] = p3(q.get('rep_n', q['rep']))
            if 'own' in q and q.get('rep_n', 0) > 0: V[f'{NAME[tag]}T{t}G'] = f"{q['own']/q['rep_n']:.0f}" if q['own']/q['rep_n'] >= 9.5 else f"{q['own']/q['rep_n']:.1f}"
# ---------------- distance between field histories and the law in phase space (knd_replay.py --mode disp)
import glob
kv0 = 1/math.sqrt(2); pa = []; DQ = {}
for f in sorted(glob.glob(f'{R}/replay/dq_*.json')):
    tag = os.path.basename(f)[3:-5]; DQ[tag] = {int(round(r['t'])): r for r in json.load(open(f))['res']}
    for t, r in DQ[tag].items():
        if t >= 30 and r['diff'] < 0.10 and '_d2_' in tag: pa.append(r['diff']/(r['dv']*kv0))
if pa:
    pa = np.array(pa); V['PAN'] = len(pa); V['PAMED'] = f'{np.median(pa):.1f}'; V['PAMIN'] = f'{pa.min():.2f}'; V['PAMAX'] = f'{pa.max():.2f}'
    def sci(x):
        e = int(math.floor(math.log10(x))); mnt = x/10**e; return (r'$%.1f\times10^{%d}$' % (mnt, e)) if e < -1 else (f'{x:.2f}' if x < 1 else f'{x:.1f}')
    for tag, nm in (('ts_obl_d2_spec_N64_dt05', 'G64'), ('ts_obl_d2_spec_N32_dt05', 'G32'), ('ts_obl_d2_dlra_N64_r64_n4', 'L64'), ('ts_obl_d2_dlra_N64_r16_n4', 'L16')):
        if tag in DQ:
            for t in (30, 40, 50):
                if t in DQ[tag]: V[f'DV{nm}T{t}'] = sci(DQ[tag][t]['dv']); V[f'DM{nm}T{t}'] = sci(DQ[tag][t]['d_med']); V[f'DF{nm}T{t}'] = pct(DQ[tag][t]['diff'])

if S:
    r30 = [q['30'].get('rep_n', q['30']['rep']) for tag, q in S['runs'].items() if '30' in q and '_d2_' in tag and 'r8_' not in tag and 'pairs_N128_r64' != tag.split('ts_obl_d2_')[-1] and tag != S['ref']['2']]
    V['RP30MAX'] = pct(max(r30)); V['RP30N'] = len(r30)
    pk = {}
    for f in glob.glob(f'{R}/knd_h/ts_obl_d[23]_*.json'):
        j = json.load(open(f)); tag = os.path.basename(f)[:-5]
        if j.get('finished') and len(j['steps']) > 180: pk[tag] = max(x['ee'] for x in j['steps'])
    for d_, key in ((2, 'EESPREAD4'), (3, 'EESPREAD6')):
        v = [x for t, x in pk.items() if f'_d{d_}_' in t and ('spec' in t or any(f'_r{r}_' in t for r in (64, 128, 256))) and 'pairs' not in t and 'N32_dt05' not in t.replace('d3_spec_N32_dt05', '')]
        if v: V[key] = f'{100*(max(v) - min(v))/np.mean(v):.1f}'; V[key + 'N'] = len(v)
    V['PEAKS'] = {t: round(x, 1) for t, x in sorted(pk.items())}

DT = J('replay/dt_check.json')
if DT: V['DTC40'] = pct(DT['40']); V['DTC50'] = pct(DT['50'])
# ---------------- one space and one velocity dimension against a resolved solution (knd_1d.py, replay_1d.py)
S1 = J('replay/summary_1d.json')
if S1:
    r1 = {int(N): {int(t): v for t, v in r.items()} for N, r in S1['runs'].items()}; ts1 = sorted(r1[32]); V['H1TRUTH'] = f"{S1['truth']:,}".replace(',', '{,}')
    def p2(x):
        y = 100*x; return f'{y:.0f}' if y >= 9.95 else (f'{y:.1f}' if y >= 0.995 else (f'{y:.2f}' if y >= 0.095 else f'{y:.1g}'))
    for N in (32, 64, 128, 256):
        for t in (36, 40, 44, 46, 50, 54, 60, 70): V[f'H1N{N}T{t}O'] = p2(r1[N][t]['own']); V[f'H1N{N}T{t}R'] = p2(r1[N][t]['read'])
        def cross(key, level):                       # first time at which the error exceeds the level (interpolated in the logarithm)
            for a_, b_ in zip(ts1[:-1], ts1[1:]):
                ya, yb = r1[N][a_][key], r1[N][b_][key]
                if ya < level <= yb: return a_ + (b_ - a_)*math.log(level/ya)/math.log(yb/ya)
            return None
        co, cr = cross('own', 0.01), cross('read', 0.01); V[f'H1N{N}OWN1'] = f'{co:.0f}' if co else '<30'; V[f'H1N{N}READ1'] = f'{cr:.0f}'
        gain = [(t, r1[N][t]['own']/r1[N][t]['read']) for t in ts1]; last = max(t for t, g in gain if g >= 10); V[f'H1N{N}G10'] = last; V[f'H1N{N}GMAX'] = f'{max(g for t, g in gain if t >= 36):.0f}'
    TSAT, TB = 35.5, 17.1; V['H1TSAT'] = '35.5'; V['H1TB'] = '17'; V['H1G10LO'] = f"{(V['H1N32G10'] - TSAT)/TB:.1f}"; V['H1G10HI'] = f"{(V['H1N256G10'] - TSAT)/TB:.1f}"
    def neq(N, t):                                   # grid whose state is as accurate as the history of grid N, by interpolation in the logarithm between the grids that were run
        y = r1[N][t]['read']; Ns = [32, 64, 128, 256]; e = [r1[M][t]['own'] for M in Ns]
        if y <= e[-1]: return None                    # better than the state of the finest grid
        for (Na, ea), (Nb, eb) in zip(zip(Ns[:-1], e[:-1]), zip(Ns[1:], e[1:])):
            if eb < y <= ea: return Na*(Nb/Na)**(math.log(ea/y)/math.log(ea/eb))
        return Ns[0]
    q32 = [neq(32, t)/32 for t in (36, 38, 40, 42, 44)]; V['H1EQ32LO'] = f'{min(q32):.1f}'; V['H1EQ32HI'] = f'{max(q32):.1f}'
    q64 = [neq(64, t) for t in (36, 38, 40, 42, 44, 46, 48)]; V['H1EQ64BEYOND'] = sum(x is None for x in q64); V['H1EQ64T50'] = f'{neq(64, 50)/64:.1f}'; V['H1EQ32T50'] = f'{neq(32, 50)/32:.1f}'; V['H1EQ64T60'] = f'{neq(64, 60)/64:.1f}'
    ck = {int(t): v for t, v in S1['check'].items()}; V['H1CHK4096'] = p2(max(v['4096_vs_8192'] for t, v in ck.items() if t <= 50)); V['H1CHK4096T60'] = p2(ck[60]['4096_vs_8192']); V['H1CHKREAD'] = p2(max(v['read_vs_state'] for t, v in ck.items() if t <= 52)); V['H1CHKREADT60'] = p2(ck[60]['read_vs_state'])

# ---------------- a check without a reference: field of the density of the read distribution against the stored field (knd_replay.py --mode density)
if S1:
    dn = {N: {int(r['t']): r['field_diff'] for r in (J(f'replay/dn_ts70_d1_N{N}.json') or {'res': []})['res']} for N in (32, 64, 128, 256, S1['truth'])}; base = dn[S1['truth']]
    if base:
        V['DNBASE40'] = p2(base[40]); V['DNBASE50'] = p2(base[50])
        for N in (32, 64, 128, 256):
            for t in (40, 50, 60): V[f'DN{N}T{t}'] = p2(dn[N][t])
        rat = [r1[N][t]['read']/dn[N][t] for N in (32, 64, 128, 256) for t in dn[N] if dn[N][t] > 3*base[t]]; V['DNRATLO'] = f'{min(rat):.1f}'; V['DNRATHI'] = f'{max(rat):.0f}'; V['DNRATN'] = len(rat)

# ---------------- four and six dimensions to time 70 (replay_time.py)
STm = J('replay/summary_time.json')
if STm:
    rr = STm['runs']; g_ = lambda tag, t, k: rr.get(tag, {}).get(str(t), {}).get(k)
    for tag, nm in (('ts70_d2_spec_N32', 'H4N32'), ('ts70_d2_spec_N64', 'H4N64'), ('ts70_d2_spec_N128', 'H4N128'), ('ts70_d2_dlra_N64_r64', 'H4L64'), ('ts70_d3_spec_N32', 'H6N32'), ('ts70_d3_dlra_N64_r64', 'H6L64')):
        for t in (36, 40, 44, 50, 60, 70):
            if g_(tag, t, 'own') is not None: V[f'{nm}T{t}O'] = p2(g_(tag, t, 'own')); V[f'{nm}T{t}R'] = p2(g_(tag, t, 'read'))
    for key, nm in (('N128_vs_N256', 'HB256'), ('K16_vs_K8', 'HBK16'), ('N64_vs_N128', 'HB64'), ('d3_N32_vs_r64', 'HB6'), ('d3_r64_vs_r128', 'HB6R')):
        b_ = STm['bound'].get(key) or {}
        for t in (30, 36, 40, 44, 46, 50, 60, 70):
            if str(t) in b_: V[f'{nm}T{t}'] = p2(b_[str(t)])
        if b_: V[f'{nm}TMAX'] = max(int(t) for t in b_)
    # largest difference between one and four or six dimensions, 32 points per dimension, until time 50, in percentage points of the state error and as a ratio of the history error
    if S1 and 'ts70_d2_spec_N32' in rr:
        d4 = [abs(rr['ts70_d2_spec_N32'][str(t)]['own'] - r1[32][t]['own']) for t in range(30, 51, 2) if str(t) in rr['ts70_d2_spec_N32']]; V['H41OWNDIFF'] = f'{100*max(d4):.1f}'
        q4 = [rr['ts70_d2_spec_N32'][str(t)]['read']/r1[32][t]['read'] for t in range(34, 51, 2) if str(t) in rr['ts70_d2_spec_N32']]; V['H41READLO'] = f'{min(q4):.2f}'; V['H41READHI'] = f'{max(q4):.2f}'

# ---------------- conserved quantities and bounds of the states (128^4 points, to time 50)
def sci2(x):
    e = int(math.floor(math.log10(abs(x)))); return r'$%.0f\times10^{%d}$' % (round(abs(x)/10**e), e)
MF = J('replay/minf.json')
for tag, nm in (('ts_obl_d2_spec_N128_dt05', 'CG'), ('ts_obl_d2_dlra_N128_r128_n4', 'CL'), ('ts_obl_d2_pairs_N128_r128_cubic', 'CTC'), ('ts_obl_d2_pairs_N128_r64', 'CTL')):
    j = J(f'knd_h/{tag}.json')
    if not j: continue
    st_ = j['steps']; s0 = st_[0]; en = lambda x: x['ke'] + x['ee']; V[nm + 'EN'] = sci2(max(abs(en(x)/en(s0) - 1) for x in st_)); V[nm + 'L2'] = pct(abs(st_[-1]['l2']/s0['l2'] - 1)); V[nm + 'MASS'] = sci2(max(max(abs(x['mass']/s0['mass'] - 1) for x in st_), 1e-16))
    if MF and MF.get(tag) is not None: V[nm + 'MIN'] = pct(abs(MF[tag]))
for tag, nm in (('ts_obl_d2_pairs_N128_r64_norenorm', 'CTLMD'), ('ts_obl_d2_pairs_N128_r128_cubic_norenorm', 'CTCMD')):
    j = J(f'knd_h/{tag}.json')
    if j and len(j['steps']) > 240: V[nm] = sci2(max(abs(x['mass']/j['steps'][0]['mass'] - 1) for x in j['steps'])); V[nm + 'EE'] = f"{max(x['ee'] for x in j['steps']):.1f}"

MS = J('replay/modes_summary.json')
if MS:
    for m_ in (1, 2, 3, 4):
        for t in (30, 40, 50): V[f'MM{m_}T{t}'] = pct(MS[f'mm_d2_N128_m{m_}'][str(t)])
        V[f'MM{m_}N'] = MS[f'mm_d2_N128_m{m_}']['numbers_per_step']
    V['MMFULLN'] = MS['full_numbers_per_step']; V['TSLO'] = pct(min(MS[k][str(t)] for k in ('ts_d2_N128_s2', 'ts_d2_N128_s4') for t in (30, 40, 50))); V['TSHI'] = pct(max(MS[k][str(t)] for k in ('ts_d2_N128_s2', 'ts_d2_N128_s4') for t in (30, 40, 50)))
    ps = MS.get('pic_sec', {})
    if 'pic_d2_N128' in ps: V['PICSEC4'] = f"{ps['pic_d2_N128'][-1]:.0f}"
    if 'pic_d3_N32' in ps: V['PICSEC6'] = f"{ps['pic_d3_N32'][-1]:.0f}"; V['PICT6'] = '40'

# ---------------- step times of the tensor trains with no other job on the card (q_excl.sh, q_excl2.sh)
t4 = J('knd_t/tt_d2_N128_r128_cubic.json'); t6 = J('knd_t/tt_d3_N64_r64_cubic.json'); tn = J('knd_h/ts_obl_d2_pairs_N128_r128_cubic_norenorm.json')
if t4 and t6:
    V['TT4TEARLY'] = f"{np.median(t4['sec'][2:]):.1f}"; V['TT6T'] = f"{np.median(t6['sec'][2:]):.0f}"
    if tn and tn.get('finished'): V['TT4T'] = f"{np.median(tn['sec'][-10:]):.0f}"          # the last 13 steps of this run, at the full bond dimension, ran alone on the card

# ---------------- paired comparison on drifting buoys (ocean_buoy_paired.py)
B = J('ocean/buoy_paired.json')
if B:
    for k, tag in (('direct', 'BUOYD'), ('ar', 'BUOYA'), ('disp_plain', 'BUOYP'), ('frozen', 'BUOYF')):
        d0, lo, hi = B['diff'][k]; V[tag] = f'{abs(d0):.1f}'; V[tag + 'LO'] = f'{min(abs(lo), abs(hi)):.1f}'; V[tag + 'HI'] = f'{max(abs(lo), abs(hi)):.1f}'
    for i, (c, t) in enumerate(zip('123', B['thirds'])): V[f'BTRAV{c}'] = f"{t['travel_km']:.0f}"; V[f'BDIR{c}'] = f"{-t['diff']['direct'][0]:.1f}"; V[f'BROLL{c}'] = f"{-t['diff']['ar'][0]:.1f}"; V[f'BPLAIN{c}'] = f"{t['diff']['disp_plain'][0]:+.1f}"
    V['BUOYTDLO'] = f"{min(min(abs(t['diff']['direct'][1]), abs(t['diff']['direct'][2])) for t in B['thirds']):.1f}"
json.dump(V, open(f'{R}/paper_values_1227b.json', 'w'), indent=1)
for k, v in V.items(): print(f'{k:12s} {v}')
