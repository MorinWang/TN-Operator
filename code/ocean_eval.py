"""Test-period evaluation of the ocean flow-map forecasts. Every number in the result files is computed here.
grid    : separation (km) between predicted and true particle positions, forward days 1..14 and backward leads 3, 7, 14, for
          particles on the cell centres of the interior box; by region, by eddy-energy quartile; per-date sums kept for intervals.
drifter : real drifters (GDP 6-hourly). A segment is a drifter with an unbroken 14-day record inside the box from 00 UTC of a test day.
          Predicted positions after 1..14 days against the observed ones; 'truth' (particles in the true currents) is the ceiling.
tracer  : a sharp tracer carried by predicted and by true backward maps on grids 16x and 64x finer than the data; front displacement.
examples: fields and maps of one test day per region, for the figure.
timing  : seconds per forecast of every method.
usage: python ocean_eval.py grid|drifter|tracer|examples|timing [--stride 1] [--only tag,tag]"""
import argparse, glob, json, os, re, time, numpy as np, torch
from ocean_data import *
from ocean_models import *
from ocean_qg import qg_seq
R = os.environ.get('OCEAN_RESULTS', '/root/tnop/results/ocean'); dev = 'cuda'; DAYS = list(range(1, TMAX+1)); NOLEARN = ('frozen', 'damped', 'clim') + (('qg',) if os.path.exists(f'{R}/qg_fit.json') else ())

def registry(only=None):
    """trained models: {tag: [(name, cfg), ...]} with one entry per seed"""
    reg = {}
    for f in sorted(glob.glob(f'{R}/*.json')):
        try: cfg = json.load(open(f)).get('args')
        except Exception: continue
        if not isinstance(cfg, dict) or 'method' not in cfg or not os.path.exists(f[:-5] + '.pt'): continue
        tag = re.sub(r'_s\d+$', '', cfg['name'])
        if only and tag not in only: continue
        reg.setdefault(tag, []).append((cfg['name'], cfg))
    return reg

def load(cfg):
    cin = 3*cfg['hist'] + NSTATIC
    if cfg['method'] == 'flowmap': net = OceanFlowMap(cin, TMAX, cfg['kind'], cfg['width'], cfg['nsub'], bool(cfg['free']))
    elif cfg['method'] == 'ar': net = FieldAR(cin, cfg['hist'], cfg['kind'], cfg['width'])
    elif cfg['method'] == 'direct': net = FieldDirect(cin, cfg['kind'], cfg['width'])
    elif cfg['method'] == 'qgc': net = QGCorr(cin, cfg['kind'], cfg['width'])
    elif cfg['method'] == 'flowmap_qg': net = OceanFlowMapQG(cin + 2*TMAX, TMAX, cfg['kind'], cfg['width'], cfg['nsub'], False)
    else: net = DispNet(cin, cfg['kind'], cfg['width'], cfg['base'], cfg['nsub'])
    net.load_state_dict(torch.load(f'{R}/{cfg["name"]}.pt', map_location='cpu')); return net.to(dev).eval()

def sub(b, h):
    o = dict(b); o['x'] = b['x'][:, -h:]; return o

def needqg(M): return any(m[0] == 'qg' or (m[2] and m[2]['method'] in ('qgc', 'flowmap_qg')) for m in M)

def all_methods(a):
    reg = registry(a.only.split(',') if a.only else None); M = [(k, k, None, None) for k in NOLEARN]
    for tag, runs in reg.items():
        for name, cfg in runs: M.append((name, tag, cfg, load(cfg)))
    return M, max([3] + [m[2]['hist'] for m in M if m[2]])

def run(m, ds, b, X0=None, fwd_days=DAYS):
    name, tag, cfg, net = m
    return predict(cfg['method'], net, ds, sub(b, cfg['hist']), X0, fwd_days) if cfg else predict(name, None, ds, b, X0, fwd_days)

def dump(obj, path):
    """json without NaN (written as null)"""
    def fix(o):
        if isinstance(o, dict): return {k: fix(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [fix(v) for v in o]
        if isinstance(o, float) and not math.isfinite(o): return None
        return o
    json.dump(fix(obj), open(path, 'w'))

# ---------------------------------------------------------------------------------- gridded particles
@torch.no_grad()
def eval_grid(a):
    ds = Ocean(labels=False); M, hmax = all_methods(a); idx = ds.index('test', hmax, clean=True, stride=a.stride); n = len(idx)
    r0, r1, c0, c1 = EVAL_BOX; box = torch.zeros(H, W, dtype=torch.bool, device=dev); box[r0:r1, c0:c1] = True; cls = []
    for m in ds.meta:      # eddy-energy quartile of each interior ocean cell (training years)
        e = m['eke']; sel = (m['mask'] > 0) & box.cpu().numpy(); q = np.quantile(e[sel], [0.25, 0.5, 0.75]); c = np.digitize(e, q); c[~sel] = -1
        cls.append(torch.tensor(c, device=dev).reshape(-1))
    A = {m[0]: np.full((n, 17, 5, 2), np.nan, np.float32) for m in M}; disp_true = np.zeros((n, 17, 5, 2), np.float32); t0 = time.time()
    def acc(e, ok, c):
        out = []
        for q in (None, 0, 1, 2, 3):
            mm = ok if q is None else ok & (c == q); out.append(torch.stack([(e*mm).sum(1), mm.sum(1).float()], -1))
        return torch.stack(out, 1)
    for i in range(0, n, a.bs):
        ch = idx[i:i+a.bs]; b = ds.batch(ch, hmax, dev, future=TMAX, labels=False); B = len(ch); X0 = grid(dev, B); b['qg'] = qg_seq(b) if needqg(M) else None
        V = torch.cat([b['x'][:, -1:, 1:3], b['fut'][:, :, 1:3]], 1); T = true_maps(V, b['mask'], LEADS, DAYS)
        c = torch.stack([cls[r] for r, t in ch]); inb = box.reshape(1, -1)
        tgt = [(T['fwd'][d], T['fwd_ok'][d] & inb) for d in DAYS] + [(T['bwd'][L], T['bwd_ok'][L] & inb) for L in LEADS]
        disp_true[i:i+B] = torch.stack([acc(dist_km(P, X0), ok, c) for P, ok in tgt], 1).cpu().numpy()
        for m in M:
            bwd, fwd = run(m, ds, b); pr = [fwd.get(d) for d in DAYS] + [bwd[L] for L in LEADS]
            for s, (P, (Tt, ok)) in enumerate(zip(pr, tgt)):
                if P is not None: A[m[0]][i:i+B, s] = acc(dist_km(P, Tt), ok, c).cpu().numpy()
        if (i//a.bs) % 5 == 0: print(f'grid {i}/{n} [{time.time()-t0:.0f}s]', flush=True)
    reg = np.array([r for r, t in idx]); day = np.array([int(ds.meta[r]['day'][t]) for r, t in idx])
    np.savez_compressed(f'{R}/eval_grid_arrays.npz', region=reg, day=day, disp_true=disp_true, **{'m_' + k: v for k, v in A.items()})
    summarise_grid(ds.regions)

def summarise_grid(regions=('gulf', 'kuro')):
    z = np.load(f'{R}/eval_grid_arrays.npz'); reg = z['region']; day = z['day']; names = [k[2:] for k in z.files if k.startswith('m_')]
    tags = {}
    for nm in names: tags.setdefault(re.sub(r'_s\d+$', '', nm), []).append(nm)
    sels = dict(all=np.ones(len(reg), bool), **{r: reg == i for i, r in enumerate(regions)}); out = dict(days=DAYS, leads=LEADS, slots='fwd day 1..14, then bwd lead 3,7,14',
        classes='all, eddy-energy quartile 1 (calm) .. 4 (energetic)', n_dates={k: int(v.sum()) for k, v in sels.items()}, methods={}, seeds={t: v for t, v in tags.items()})
    def ratio(x, sel): s = np.nansum(x[sel], 0); return s[..., 0]/s[..., 1]             # (17,5)
    fro = z['m_frozen']; blocks = reg*100000 + day//30
    out['true_displacement_km'] = {k: ratio(z['disp_true'], s).tolist() for k, s in sels.items()}
    for tag, nms in tags.items():
        o = {}
        for k, s in sels.items():
            E = np.stack([ratio(z['m_' + nm], s) for nm in nms]); F0 = ratio(fro, s); sk = 1 - E/F0
            o[k] = dict(km=E.mean(0).tolist(), km_sd=E.std(0).tolist(), skill=sk.mean(0).tolist(), skill_sd=sk.std(0).tolist(), per_seed_km=E[:, :, 0].tolist())
            # 95% interval of the pooled skill (seed-averaged error), block bootstrap over 30-day blocks
            Em = np.nanmean(np.stack([z['m_' + nm][s][:, :, 0, 0] for nm in nms]), 0); F = fro[s][:, :, 0, 0]; C = fro[s][:, :, 0, 1]
            rng = np.random.default_rng(0); ub = np.unique(blocks[s]); Sb = np.array([[Em[blocks[s] == u].sum(0), F[blocks[s] == u].sum(0)] for u in ub])
            bs = np.array([(lambda i: 1 - Sb[i, 0].sum(0)/Sb[i, 1].sum(0))(rng.integers(0, len(ub), len(ub))) for _ in range(1000)])
            o[k]['skill_ci95'] = np.percentile(bs, [2.5, 97.5], axis=0).T.tolist()
        out['methods'][tag] = o
    # each test year on its own (both regions pooled): mean separation, skill over frozen currents, spread over seeds
    yr = day.astype('datetime64[D]').astype('datetime64[Y]').astype(int) + 1970; out['by_year'] = {}
    for y in sorted(set(yr.tolist())):
        sy = yr == y; F0 = ratio(fro, sy)[:, 0]; out['by_year'][str(y)] = dict(n_dates=int(sy.sum()), true_displacement_km=ratio(z['disp_true'], sy)[:, 0].tolist(), methods={})
        for tag, nms in tags.items():
            E = np.stack([ratio(z['m_' + nm], sy)[:, 0] for nm in nms]); out['by_year'][str(y)]['methods'][tag] = dict(km=E.mean(0).tolist(), km_sd=E.std(0).tolist(), skill=(1 - E/F0).mean(0).tolist(), skill_sd=(1 - E/F0).std(0).tolist())
    dump(out, f'{R}/eval_grid.json'); L = [2, 6, 13]
    for tag, o in out['methods'].items():
        print(f'{tag:>22s} fwd km d3/7/14: ' + ' '.join(f'{o["all"]["km"][s][0]:7.2f}' for s in L) + '  skill: ' + ' '.join(f'{o["all"]["skill"][s][0]:+.3f}' for s in L)
              + '  bwd skill: ' + ' '.join(f'{o["all"]["skill"][s][0]:+.3f}' for s in (14, 15, 16)), flush=True)

# ---------------------------------------------------------------------------------- drifters
def drifter_segments(ds, idx):
    """{(r, t0 index): [(id, drogued, track (57,2) index coordinates)]} for test days"""
    import pandas as pd
    want = {}
    for r, t in idx: want.setdefault(r, {})[int(ds.meta[r]['day'][t])] = t
    out = {}; nid = [set(), set()]
    for r, regn in enumerate(ds.regions):
        fs = sorted(glob.glob(f'{RAW}/drifter_{regn}_*.csv'))
        if not fs: continue
        df = pd.concat([pd.read_csv(f, skiprows=[1], dtype={'ID': str}) for f in fs]).drop_duplicates(['ID', 'time'])
        ep = pd.Timestamp('1970-01-01', tz='UTC'); df['n'] = ((pd.to_datetime(df['time'], utc=True) - ep).dt.total_seconds()//21600).astype('int64')
        df['lost'] = (pd.to_datetime(df['drogue_lost_date'], errors='coerce', utc=True) - ep).dt.total_seconds().fillna(4e18)      # empty = drogue still attached
        df['x'] = (df['longitude'] - REGIONS[regn]['lon0'])/DEG; df['y'] = (df['latitude'] - LAT0)/DEG; mask = ds.meta[r]['mask']
        for ID, g in df.sort_values('n').groupby('ID'):
            nn = g['n'].values; xy = g[['x', 'y']].values; lost_s = float(g['lost'].values[0])
            for j, k in enumerate(nn):
                if k % 4 or (k//4) not in want[r] or j + 56 >= len(nn) or nn[j+56] != k + 56: continue
                tr = xy[j:j+57]
                if tr[:, 0].min() < 0 or tr[:, 0].max() > W-1 or tr[:, 1].min() < 0 or tr[:, 1].max() > H-1: continue
                if mask[int(round(tr[0, 1])), int(round(tr[0, 0]))] < 0.5: continue
                drog = (lost_s > 86400) and (lost_s >= (k + 56)*21600)
                out.setdefault((r, want[r][k//4]), []).append((ID, bool(drog), tr.astype(np.float32))); nid[r].add(ID)
    return out, [len(s) for s in nid]

@torch.no_grad()
def eval_drifter(a):
    ds = Ocean(labels=False); M, hmax = all_methods(a); idx = ds.index('test', hmax, clean=True); seg, nid = drifter_segments(ds, idx)
    keys = sorted(seg); names = ['truth'] + [m[0] for m in M]; rows = []; P = {k: [] for k in names}; t0 = time.time()
    for i in range(0, len(keys), a.bs):
        ch = keys[i:i+a.bs]; b = ds.batch(ch, hmax, dev, future=TMAX, labels=False); B = len(ch); nmax = max(len(seg[k]) for k in ch); b['qg'] = qg_seq(b) if needqg(M) else None
        X0 = torch.full((B, nmax, 2), 50.0, device=dev)
        for j, k in enumerate(ch):
            X0[j, :len(seg[k])] = torch.tensor(np.stack([s[2][0] for s in seg[k]]), device=dev)
        V = torch.cat([b['x'][:, -1:, 1:3], b['fut'][:, :, 1:3]], 1); res = {'truth': rk4(V, X0, 0, TMAX, record=set(DAYS))[0]}
        for m in M: res[m[0]] = run(m, ds, b, X0)[1]
        for j, k in enumerate(ch):
            for q, s in enumerate(seg[k]): rows.append((k[0], int(ds.meta[k[0]]['day'][k[1]]), s[0], s[1], s[2]))
            for nm in names:
                P[nm].append(torch.stack([res[nm][d][j, :len(seg[k])] if d in res[nm] else torch.full((len(seg[k]), 2), float('nan'), device=dev) for d in DAYS], 1).cpu().numpy())
        if (i//a.bs) % 10 == 0: print(f'drifter {i}/{len(keys)} [{time.time()-t0:.0f}s]', flush=True)
    P = {k: np.concatenate(v) for k, v in P.items()}                                   # (nseg,14,2)
    obs = np.stack([r[4][4::4] for r in rows]); x0 = np.stack([r[4][0] for r in rows])  # observed positions after 1..14 days
    def km(A_, B_):
        latm = np.deg2rad(LAT0 + DEG*0.5*(A_[..., 1] + B_[..., 1])); return np.hypot((A_[..., 0]-B_[..., 0])*DEG*KM*np.cos(latm), (A_[..., 1]-B_[..., 1])*DEG*KM)
    err = {k: km(v, obs) for k, v in P.items()}; reg = np.array([r[0] for r in rows]); drog = np.array([r[3] for r in rows]); ids = np.array([r[2] for r in rows])
    travel = km(obs, x0[:, None]); uid, inv = np.unique(ids, return_inverse=True)
    np.savez_compressed(f'{R}/eval_drifter_arrays.npz', region=reg, day=np.array([r[1] for r in rows]), drogued=drog, id_index=inv, travel=travel.astype(np.float32),
                        **{'e_' + k: v.astype(np.float32) for k, v in err.items()})
    # example tracks for the figure: 10 drogued segments per region, spread over the test period
    rng = np.random.default_rng(0); ex = []
    for r in range(len(ds.regions)):
        c = np.where((reg == r) & drog)[0]
        if len(c): ex += list(rng.choice(c, min(10, len(c)), replace=False))
    lonlat = lambda X, r: np.stack([REGIONS[ds.regions[r]]['lon0'] + DEG*X[..., 0], LAT0 + DEG*X[..., 1]], -1)
    np.savez_compressed(f'{R}/eval_drifter_examples.npz', region=reg[ex], obs=np.stack([lonlat(rows[i][4], reg[i]) for i in ex]),
                        **{'p_' + k: np.stack([lonlat(v[i], reg[i]) for i in ex]) for k, v in P.items()})
    tags = {}
    for nm in names: tags.setdefault(re.sub(r'_s\d+$', '', nm), []).append(nm)
    out = dict(days=DAYS, n_drifters_by_region=nid, source_last_day='2025-06-18', groups={})
    for gname, sel in (('drogued', drog), ('undrogued', ~drog), ('drogued_gulf', drog & (reg == 0)), ('drogued_kuro', drog & (reg == 1))):
        if sel.sum() == 0: continue
        g = dict(n_segments=int(sel.sum()), n_drifters=int(len(np.unique(inv[sel]))), travel_km_mean=travel[sel].mean(0).tolist(), methods={})
        rng = np.random.default_rng(0); u = np.unique(inv[sel]); byid = {q: np.where(sel & (inv == q))[0] for q in u}
        bi = [np.concatenate([byid[q] for q in rng.choice(u, len(u))]) for _ in range(500)]            # bootstrap over drifters
        Ef = err['frozen']
        for tag, nms in tags.items():
            E = np.nanmean(np.stack([err[nm] for nm in nms]), 0)                       # seed-averaged error per segment
            per_seed = np.stack([err[nm][sel].mean(0) for nm in nms])
            g['methods'][tag] = dict(mean_km=per_seed.mean(0).tolist(), mean_km_sd=per_seed.std(0).tolist(), median_km=np.median(E[sel], 0).tolist(),
                                     skill_vs_frozen=(1 - E[sel].mean(0)/Ef[sel].mean(0)).tolist(),
                                     skill_ci95=np.percentile(np.array([1 - E[i].mean(0)/Ef[i].mean(0) for i in bi]), [2.5, 97.5], axis=0).T.tolist(),
                                     mean_km_ci95=np.percentile(np.array([E[i].mean(0) for i in bi]), [2.5, 97.5], axis=0).T.tolist())
        out['groups'][gname] = g
    dump(out, f'{R}/eval_drifter.json')
    for gname, g in out['groups'].items():
        print(gname, g['n_segments'], 'segments', g['n_drifters'], 'drifters; travel km d3/7/14', [round(g['travel_km_mean'][s], 1) for s in (2, 6, 13)])
        for tag, o in g['methods'].items(): print(f'  {tag:>22s} km d3/7/14: ' + ' '.join(f'{o["mean_km"][s]:7.2f}' for s in (2, 6, 13)) + '  skill: ' + ' '.join(f'{o["skill_vs_frozen"][s]:+.3f}' for s in (2, 6, 13)), flush=True)

# ---------------------------------------------------------------------------------- tracer
def front_stats(c_pred, c_true, valid):
    """distance (fine cells) from each point of the true 0.5-contour to the predicted 0.5-contour; mismatched-area fraction"""
    from scipy.ndimage import distance_transform_edt, binary_erosion
    def front(c):
        bn = c > 0.5; f = np.zeros_like(bn); f[:-1] |= bn[:-1] != bn[1:]; f[:, :-1] |= bn[:, :-1] != bn[:, 1:]; return f
    v = binary_erosion(valid, iterations=8); ft = front(c_true) & v; fp = front(c_pred)
    if ft.sum() == 0 or fp.sum() == 0: return dict(front_cells_true=int(ft.sum()), mean=None, median=None, p90=None, mismatch_area=None)
    d = distance_transform_edt(~fp)[ft]
    return dict(front_cells_true=int(ft.sum()), mean=float(d.mean()), median=float(np.median(d)), p90=float(np.percentile(d, 90)),
                mismatch_area=float(((c_pred > 0.5) != (c_true > 0.5))[v].mean()))

@torch.no_grad()
def eval_tracer(a):
    """window: rows 32..80, columns 48..144 of the box (12 x 24 deg). Tracer at day t0: bands in latitude, period 4 deg, front width ~3 fine cells,
    plus a disk of radius 1.5 deg. c(x, t0+lead) = c0(backward map(x)); evaluated on dense fine grids (s = 16, 64 per data cell)."""
    ds = Ocean(labels=False); only = a.only.split(',') if a.only else ['flowmap', 'ar', 'direct', 'disp']
    reg = registry(only); M = [(k, k, None, None) for k in ('frozen', 'damped')] + [(runs[0][0], tag, runs[0][1], load(runs[0][1])) for tag, runs in reg.items()]
    hmax = max([3] + [m[2]['hist'] for m in M if m[2]]); r0, r1, c0, c1 = 32, 80, 48, 144; out = dict(window=[r0, r1, c0, c1], cases=[]); img = {}
    dates = a.date.split(','); multi = len(dates) > 1          # several dates: statistics only (file eval_tracer_multi.json), pictures from a single date
    for regn, date in [(g, d) for d in dates for g in ('gulf', 'kuro')]:
        r = ds.regions.index(regn); t = int(np.where(ds.meta[r]['day'] == day_of(date))[0][0]); b = ds.batch([(r, t)], hmax, dev, future=TMAX, labels=False); b['qg'] = qg_seq(b) if needqg(M) else None
        V = torch.cat([b['x'][:, -1:, 1:3], b['fut'][:, :, 1:3]], 1); oc = b['mask']
        # stage velocities / daily sequences of each method, computed once
        seqs = {}
        for m in M:
            name, tag, cfg, net = m
            if cfg is None: seqs[tag] = ('seq', b['qg'] if name == 'qg' else baseline_seq(name, b['x'][:, -1, 1:3], b['clim'], b['rho']))
            elif cfg['method'] == 'ar': seqs[tag] = ('seq', ar_seq(net, ds, sub(b, cfg['hist']))[0])
            elif cfg['method'] == 'direct': seqs[tag] = ('seq', direct_seq(net, ds, sub(b, cfg['hist']))[0])
            elif cfg['method'] == 'qgc': seqs[tag] = ('seq', qgc_seq(net, ds, sub(b, cfg['hist']))[0])
            elif cfg['method'] == 'flowmap': bb = sub(b, cfg['hist']); seqs[tag] = ('stage', net.velocities(inputs(ds, bb['x'], bb['st']), bb['x'][:, -1, 1:3], bb['mask']), cfg['nsub'])
            else: seqs[tag] = ('disp', net, cfg)
        for s in [int(q) for q in a.scales.split(',')]:
            ny, nx = (r1-r0)*s, (c1-c0)*s; ys = r0 - 0.5 + (torch.arange(ny, device=dev, dtype=torch.float64) + 0.5)/s; xs = c0 - 0.5 + (torch.arange(nx, device=dev, dtype=torch.float64) + 0.5)/s
            wf = 1.5/s                                                           # front half-width in data cells
            def c_init(X):
                y = X[..., 1].double(); x = X[..., 0].double(); per = 16.0
                band = 0.5*(1 + torch.tanh(torch.sin(2*math.pi*(y - r0)/per)*(per/(2*math.pi))/wf))
                disk = 0.5*(1 + torch.tanh((6.0 - torch.sqrt(((x - 0.5*(c0+c1))*math.cos(math.radians(lat_of(0.5*(r0+r1)))))**2 + (y - 0.5*(r0+r1))**2))/wf))
                return band.float(), disk.float()
            for L in LEADS:
                fields = {}
                for tag in ['truth'] + [m[1] for m in M]:
                    t1 = time.time(); band = np.zeros((ny, nx), np.float32); disk = np.zeros((ny, nx), np.float32); val = np.zeros((ny, nx), bool); rows = max(1, (1 << 21)//nx)
                    for j in range(0, ny, rows):
                        yy, xx = torch.meshgrid(ys[j:j+rows], xs, indexing='ij'); X0 = torch.stack([xx, yy], -1).reshape(1, -1, 2).float()
                        if tag == 'truth': o, al = rk4(V, X0, L, 0, oc); X = o[0]
                        else:
                            q = seqs[tag]; al = None
                            if q[0] == 'seq': X = rk4(q[1], X0, L, 0)[0][0]
                            elif q[0] == 'stage': X = stage_maps(q[1], X0, (L,), q[2], fwd_days=(1,))[0][L]
                            else: bb = sub(b, q[2]['hist']); X = q[1](inputs(ds, bb['x'], bb['st']), bb['x'][:, -1, 1:3], bb['mask'], X0)[0][L]
                        cb, cd = c_init(X[0]); band[j:j+rows] = cb.reshape(-1, nx).cpu().numpy(); disk[j:j+rows] = cd.reshape(-1, nx).cpu().numpy()
                        if al is not None: val[j:j+rows] = al.reshape(-1, nx).cpu().numpy()
                    fields[tag] = (band, disk, val); print(f'tracer {regn} s={s} lead {L} {tag} [{time.time()-t1:.0f}s]', flush=True)
                valid = fields['truth'][2]
                for tag in [m[1] for m in M]:
                    rec = dict(region=regn, date=date, s=s, lead=L, method=tag, valid_frac=float(valid.mean()), cell_km=DEG*KM/s)
                    rec['band'] = front_stats(fields[tag][0], fields['truth'][0], valid); rec['disk'] = front_stats(fields[tag][1], fields['truth'][1], valid)
                    # sharpness: fraction of the window with 0.1 < c < 0.9, per front cell
                    rec['band']['width_cells'] = float(((fields[tag][0] > 0.1) & (fields[tag][0] < 0.9)).sum()/max(1, rec['band']['front_cells_true']))
                    out['cases'].append(rec); print(json.dumps(rec), flush=True)
                if L in (7, 14) and not multi:           # pictures: whole window (block means to 4 per data cell) and a zoom of 6 x 6 data cells
                    zy, zx = (r1-r0)//2 - 3, (c1-c0)//2 - 9
                    for tag in ['truth'] + [m[1] for m in M]:
                        bnd = fields[tag][0]; f = s//4
                        if s == min(int(q) for q in a.scales.split(',')): img[f'{regn}_L{L}_{tag}_full'] = (bnd.reshape(ny//f, f, nx//f, f).mean((1, 3))*255).astype(np.uint8)
                        img[f'{regn}_L{L}_{tag}_zoom{s}'] = (bnd[zy*s:(zy+6)*s, zx*s:(zx+6)*s]*255).astype(np.uint8)
                    out['zoom_cells'] = [r0 + zy, r0 + zy + 6, c0 + zx, c0 + zx + 6]
                del fields
        if multi: continue
        # what the data grid itself can carry: the same tracer advected on the 0.25 deg grid, one semi-Lagrangian step per day (true currents)
        s = 1; yy, xx = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32), torch.arange(W, device=dev, dtype=torch.float32), indexing='ij'); Xg = torch.stack([xx, yy], -1).reshape(1, -1, 2)
        wf = 1.5; c = 0.5*(1 + torch.tanh(torch.sin(2*math.pi*(yy - r0)/16.0)*(16.0/(2*math.pi))/wf))[None, None]
        for dday in range(1, TMAX+1):
            Xb = rk4(V[:, dday-1:dday+1], Xg, 1, 0)[0][0]; c = sample(c, Xb).permute(0, 2, 1).reshape(1, 1, H, W)
            if dday in (7, 14): img[f'{regn}_L{dday}_grid025'] = (c[0, 0, r0:r1, c0:c1]*255).byte().cpu().numpy()
    if multi:
        # mean and spread over the dates of the mismatched area (banded tracer) and of the median front displacement, per method, scale and lead
        out['summary'] = {}
        for tag in sorted(set(c['method'] for c in out['cases'])):
            for sc in sorted(set(c['s'] for c in out['cases'])):
                for L in LEADS:
                    cs = [c for c in out['cases'] if c['method'] == tag and c['s'] == sc and c['lead'] == L and c['band'].get('median') is not None]; fz = {(c['region'], c['date']): c for c in out['cases'] if c['method'] == 'frozen' and c['s'] == sc and c['lead'] == L}
                    mm = np.array([c['band']['mismatch_area'] for c in cs]); fm = np.array([fz[(c['region'], c['date'])]['band']['mismatch_area'] for c in cs]); fd = np.array([c['band']['median'] for c in cs])
                    out['summary'][f'{tag}_s{sc}_L{L}'] = dict(n=len(cs), mismatch_area_mean=float(mm.mean()), mismatch_area_sd=float(mm.std()), mismatch_area_relative_to_frozen=float(mm.sum()/fm.sum()),
                                                            cases_better_than_frozen=int((mm < fm).sum()), front_median_cells_mean=float(fd.mean()), front_median_cells_sd=float(fd.std()))
        dump(out, f'{R}/eval_tracer_multi.json'); return
    dump(out, f'{R}/eval_tracer.json'); np.savez_compressed(f'{R}/eval_tracer_images.npz', **img)

# ---------------------------------------------------------------------------------- cost of one forecast
@torch.no_grad()
def eval_timing(a):
    """seconds per forecast (network plus maps of the three leads, backward and forward, on the 21,504 cell centres), batch of 16, median of 5"""
    ds = Ocean(labels=False); M, hmax = all_methods(a); idx = ds.index('test', hmax, clean=True, stride=40)[:16]; b = ds.batch(idx, hmax, dev, labels=False); out = {}
    for m in M:
        if m[1] in out: continue
        ts = []
        for k in range(6):
            torch.cuda.synchronize(); t0 = time.time(); run(m, ds, b, fwd_days=LEADS); torch.cuda.synchronize(); ts.append((time.time() - t0)/len(idx))
        out[m[1]] = dict(sec_per_forecast=float(np.median(ts[1:])), network_passes=dict(flowmap=1, disp=1, direct=1, ar=TMAX).get(m[2]['method'], 0) if m[2] else 0)
        print(m[1], out[m[1]], flush=True)
    dump(out, f'{R}/eval_timing.json')

# ---------------------------------------------------------------------------------- examples for the figure
@torch.no_grad()
def eval_examples(a):
    ds = Ocean(labels=False); reg = registry(['flowmap', 'ar', 'direct', 'disp']); M = [(k, k, None, None) for k in ('frozen', 'damped')] + [(runs[0][0], tag, runs[0][1], load(runs[0][1])) for tag, runs in reg.items()]
    hmax = max([3] + [m[2]['hist'] for m in M if m[2]]); out = {}
    for r, regn in enumerate(ds.regions):
        m = ds.meta[r]; t = int(np.where(m['day'] == day_of(a.date))[0][0]); b = ds.batch([(r, t)], hmax, dev, future=TMAX, labels=False)
        V = torch.cat([b['x'][:, -1:, 1:3], b['fut'][:, :, 1:3]], 1); T = true_maps(V, b['mask'], LEADS, LEADS); X0 = grid(dev)
        out[f'{regn}_lat'] = m['lat']; out[f'{regn}_lon'] = m['lon']; out[f'{regn}_mask'] = m['mask']; out[f'{regn}_clim'] = m['clim'].astype(np.float16); out[f'{regn}_eke'] = m['eke'].astype(np.float32)
        out[f'{regn}_day0'] = b['x'][0, -1].cpu().numpy().astype(np.float16); out[f'{regn}_day14'] = b['fut'][0, -1].cpu().numpy().astype(np.float16)
        for L in LEADS:
            out[f'{regn}_bwd{L}_truth'] = (T['bwd'][L] - X0)[0].reshape(H, W, 2).cpu().numpy().astype(np.float16); out[f'{regn}_bwd{L}_ok'] = T['bwd_ok'][L][0].reshape(H, W).cpu().numpy()
            for mm in M:
                bwd, fwd = run(mm, ds, b, fwd_days=LEADS); out[f'{regn}_bwd{L}_{mm[1]}'] = (bwd[L] - X0)[0].reshape(H, W, 2).cpu().numpy().astype(np.float16)
        for mm in M:
            if mm[2] and mm[2]['method'] == 'flowmap':
                bb = sub(b, mm[2]['hist']); mm[3].velocities(inputs(ds, bb['x'], bb['st']), bb['x'][:, -1, 1:3], bb['mask'])
                if mm[3].h is not None: out[f'{regn}_stage_h'] = mm[3].h[0].cpu().numpy().astype(np.float16)       # (14,H,W) metres
        out[f'{regn}_sla_future'] = b['fut'][0, :, 0].cpu().numpy().astype(np.float16)
    np.savez_compressed(f'{R}/eval_examples.npz', date=a.date, **out)

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('what'); p.add_argument('--stride', type=int, default=1); p.add_argument('--bs', type=int, default=24)
    p.add_argument('--only', default=''); p.add_argument('--date', default='2025-03-01'); p.add_argument('--scales', default='16,64'); a = p.parse_args()
    dict(grid=eval_grid, drifter=eval_drifter, tracer=eval_tracer, examples=eval_examples, timing=eval_timing, summary=lambda a: summarise_grid())[a.what](a)
