"""Ocean task: forecast Lagrangian flow maps of satellite-derived surface currents (no closed coarse model exists).
Data   : daily 0.25 deg sea-level anomaly and absolute geostrophic currents (NOAA/NESDIS/STAR multi-mission altimetry),
         two boxes of 112 x 192 cells (28 x 48 deg): 'gulf' (Gulf Stream extension) and 'kuro' (Kuroshio extension).
Split  : by time, strictly. train <= 2022-12-31, val = 2023, test >= 2024-01-01. A sample is a forecast day t0; it belongs to a
         split only if its whole window [t0-hist+1, t0+14] does. Climatology and all statistics use training days only.
Labels : flow maps of the TRUE daily currents over 3, 7, 14 days. Particles start on the cell centres and are integrated with RK4
         (step 1/8 day), velocity linear in time between the daily fields and bilinear in space. The integration is done in
         longitude-latitude coordinates with the spherical metric,  dlon/dt = u/(R cos(lat)), dlat/dt = v/R, the latitude being
         the particle's own. Distances between two nearby positions use the local tangent plane at their mean latitude.
         'bwd' (backward map): where the water that is at x on day t0+lead was on day t0.  'fwd': where the water at x on day t0 goes.
         Land: a cell is ocean if it has a value on at least 99% of the training days (single missing days are interpolated in time); all other
         cells are land. Velocity is zero on land cells; a particle is flagged invalid if it starts on land or its nearest cell is ever land.
         Open boundaries: a particle that leaves the box is flagged invalid (and held at the edge).
Positions are in index coordinates X = (x, y), x = (lon-lon0)/0.25, y = (lat-lat0)/0.25.
usage: python ocean_data.py build [LAST_DAY|all] [nolabels]     (assemble raw chunks, masks, climatology, labels)"""
import glob, json, math, os, sys, time, numpy as np, torch, torch.nn.functional as F

D = os.environ.get('OCEAN_DATA', '/root/tnop/data/ocean'); RAW = '/root/tnop/data/ocean/raw'       # OCEAN_DATA: directory of the built arrays
R_EARTH = 6.371e6; DEG = 0.25; DR = math.radians(DEG); KM = R_EARTH*math.pi/180/1e3      # km per degree of latitude
H, W = 112, 192; LAT0 = 22.125; LEADS = (3, 7, 14); TMAX = 14; NSUB = 8; NSTATIC = 6
REGIONS = dict(gulf=dict(lon0=-79.875, name='Gulf Stream extension'), kuro=dict(lon0=132.125, name='Kuroshio extension'))
SPLITS = dict(train=('2012-01-01', '2022-12-31'), val=('2023-01-01', '2023-12-31'), test=('2024-01-01', '2026-12-31'))
EVAL_BOX = (16, 96, 24, 168)        # interior used for the gridded metrics: rows 16..95, columns 24..167 (4 deg / 6 deg margins)
G = 9.81; OMEGA = 7.2921e-5

def day_of(s): return int(np.datetime64(s, 'D').astype(int))
def lat_of(y): return LAT0 + DEG*y

# ---------------------------------------------------------------------------------- particles
def sample(Vf, X, mode='bilinear'):
    """Vf (B,C,H,W); X (B,N,2) index coordinates -> (B,N,C). Positions outside the box read the edge value."""
    g = torch.stack([2*X[..., 0]/(Vf.shape[-1]-1) - 1, 2*X[..., 1]/(Vf.shape[-2]-1) - 1], -1)[:, :, None]
    return F.grid_sample(Vf, g, mode=mode, padding_mode='border', align_corners=True)[..., 0].permute(0, 2, 1)

def to_rate(uv, y):
    """velocity (.., 2) in m/s at particles with latitude index y -> cells per day (spherical metric)"""
    c = 86400/(R_EARTH*DR); return torch.stack([uv[..., 0]*c/torch.cos(torch.deg2rad(lat_of(y))), uv[..., 1]*c], -1)

def dist_km(Xa, Xb):
    """distance in km between positions in index coordinates (local tangent plane at the mean latitude)"""
    latm = torch.deg2rad(lat_of(0.5*(Xa[..., 1] + Xb[..., 1])))
    dx = (Xa[..., 0] - Xb[..., 0])*(DEG*KM)*torch.cos(latm); dy = (Xa[..., 1] - Xb[..., 1])*(DEG*KM)
    return torch.sqrt(dx*dx + dy*dy + 1e-8)

def grid(dev, B=1):
    y, x = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32), torch.arange(W, device=dev, dtype=torch.float32), indexing='ij')
    return torch.stack([x, y], -1).reshape(1, H*W, 2).expand(B, -1, -1)

def clamp_box(X):
    return torch.stack([X[..., 0].clamp(0, W-1), X[..., 1].clamp(0, H-1)], -1)

def rk4(Vseq, X, d0, d1, ocean=None, record=None, nsub=NSUB):
    """Integrate dX/dt = V(X,t) from day d0 to day d1 (d1<d0: backward in time).
    Vseq (B,T+1,2,H,W) m/s on integer days 0..T, linear in time. ocean (B,1,H,W) float mask or None.
    Returns ({day: X}, alive): positions at the integer days in `record`, and the flag 'never left the box nor touched land'."""
    sgn = 1 if d1 > d0 else -1; h = sgn/nsub; T = Vseq.shape[1]-1; out = {}
    def field(n2):      # n2 = time in units of 1/(2 nsub) day
        k = min(n2//(2*nsub), T-1); w = (n2 - k*2*nsub)/(2*nsub)
        return Vseq[:, k] if w == 0 else (Vseq[:, k+1] if w == 1 else torch.lerp(Vseq[:, k], Vseq[:, k+1], w))
    def ok(X):
        a = (X[..., 0] >= 0) & (X[..., 0] <= W-1) & (X[..., 1] >= 0) & (X[..., 1] <= H-1)
        if ocean is not None: a = a & (sample(ocean, X, 'nearest')[..., 0] > 0.5)
        return a
    alive = ok(X); n2 = d0*2*nsub; Fa = field(n2)
    for i in range(abs(d1-d0)*nsub):
        Fm = field(n2 + sgn); Fb = field(n2 + 2*sgn)
        k1 = to_rate(sample(Fa, X), X[..., 1]); X2 = X + 0.5*h*k1
        k2 = to_rate(sample(Fm, X2), X2[..., 1]); X3 = X + 0.5*h*k2
        k3 = to_rate(sample(Fm, X3), X3[..., 1]); X4 = X + h*k3
        k4 = to_rate(sample(Fb, X4), X4[..., 1])
        X = X + (h/6)*(k1 + 2*k2 + 2*k3 + k4); alive = alive & ok(X); X = clamp_box(X); n2 += 2*sgn; Fa = Fb
        if record is not None and (i+1) % nsub == 0 and (d0 + sgn*(i+1)//nsub) in record: out[d0 + sgn*(i+1)//nsub] = X
    if record is None: out[d1] = X
    return out, alive

def true_maps(Vseq, ocean, leads=LEADS, fwd_days=None):
    """labels for a batch: dict(bwd={lead: X}, fwd={day: X}, bwd_ok={lead: flag}, fwd_ok={day: flag}); X (B,H*W,2).
    fwd_ok[day] is the flag accumulated up to that day (integration restarted per lead so that flags are per lead)."""
    B = Vseq.shape[0]; X0 = grid(Vseq.device, B); out = dict(bwd={}, bwd_ok={}, fwd={}, fwd_ok={})
    for L in leads:
        o, a = rk4(Vseq, X0, L, 0, ocean); out['bwd'][L] = o[0]; out['bwd_ok'][L] = a
    days = sorted(fwd_days or leads); X = X0; alive = None; prev = 0
    for dd in days:
        o, a = rk4(Vseq, X, prev, dd, ocean); X = o[dd]; alive = a if alive is None else alive & a; prev = dd
        out['fwd'][dd] = X; out['fwd_ok'][dd] = alive
    return out

# ---------------------------------------------------------------------------------- dataset
class Ocean:
    """Fields and labels of both regions, memory-mapped. fld[r] (T,3,H,W) float32 = (sla m, u m/s, v m/s), zero on land."""
    def __init__(s, regions=('gulf', 'kuro'), labels=True):
        s.regions = list(regions); s.meta = [dict(np.load(f'{D}/meta_{r}.npz')) for r in s.regions]
        s.fld = [np.load(f'{D}/fld_{r}.npy', mmap_mode='r') for r in s.regions]
        s.lab = [np.load(f'{D}/lab_{r}.npy', mmap_mode='r') for r in s.regions] if labels else None
        s.stats = json.load(open(f'{D}/stats.json')); s.sd = torch.tensor([s.stats['sd_sla'], s.stats['sd_uv'], s.stats['sd_uv']])
    def index(s, split, hist=3, clean=False, use_dt=True, stride=1):
        """list of (region index, t0 index). clean: no interpolated day inside the window (used for val/test)."""
        a, b = (day_of(x) for x in SPLITS[split]); out = []
        for r, m in enumerate(s.meta):
            day = m['day']; src = m['src']
            for t in range(hist-1, len(day)-TMAX, stride):
                if day[t-hist+1] < a or day[t+TMAX] > b: continue
                w = src[t-hist+1:t+TMAX+1]
                if (w == 0).any() and ((w != 0).any() or not use_dt): continue          # delayed-time product: optional, never mixed in a window
                if (w == 4).any() or (clean and (w == 3).any()): continue
                out.append((r, t))
        return out
    def static(s, r, dev):
        """(5,H,W): ocean mask, mean u, mean v (training years, normalised), sqrt(EKE) normalised, latitude feature"""
        m = s.meta[r]; sd = s.stats['sd_uv']; lat = (np.broadcast_to(m['lat'][:, None], (H, W)) - 36.0)/14.0
        return torch.tensor(np.stack([m['mask'], m['clim'][1]/sd, m['clim'][2]/sd, np.sqrt(m['eke'])/sd, lat]).astype(np.float32), device=dev)
    def batch(s, idx, hist, dev, future=0, labels=True):
        """idx: list of (r,t0). Returns dict with
        x (B,hist,3,H,W) raw fields of days t0-hist+1..t0; st (B,6,H,W) static inputs: the five of static() and the product flag;
        mask (B,1,H,W); fut (B,future,3,H,W) days t0+1..t0+future;
        lab (B,2,3,H*W,2) target positions [bwd,fwd] x leads, ok (B,2,3,H*W) validity"""
        o = dict(x=torch.tensor(np.stack([s.fld[r][t-hist+1:t+1] for r, t in idx]), device=dev))
        if not hasattr(s, '_st') or s._st[0].device != torch.device(dev): s._st = [s.static(r, dev) for r in range(len(s.regions))]
        if not hasattr(s, '_cl') or s._cl[0].device != torch.device(dev):
            s._cl = [torch.tensor(m['clim'][1:3], device=dev) for m in s.meta]; s._rho = [torch.tensor(m['rho'], device=dev, dtype=torch.float32) for m in s.meta]
        flag = torch.tensor([float(s.meta[r]['src'][t] != 0) for r, t in idx], device=dev).reshape(-1, 1, 1, 1).expand(-1, 1, H, W)     # 1 = near-real-time product, 0 = delayed-time
        o['st'] = torch.cat([torch.stack([s._st[r] for r, t in idx]), flag], 1); o['mask'] = o['st'][:, :1]
        o['clim'] = torch.stack([s._cl[r] for r, t in idx]); o['rho'] = torch.stack([s._rho[r] for r, t in idx])
        if future: o['fut'] = torch.tensor(np.stack([s.fld[r][t+1:t+future+1] for r, t in idx]), device=dev)
        if labels:
            q = torch.tensor(np.stack([s.lab[r][t] for r, t in idx]), device=dev)        # (B,2,3,2,H,W) int16
            ok = (q[:, :, :, 0] != -32768).reshape(len(idx), 2, 3, H*W)
            o['lab'] = q.float().div(256).permute(0, 1, 2, 4, 5, 3).reshape(len(idx), 2, 3, H*W, 2) + grid(dev)[0]; o['ok'] = ok
        return o
    def norm(s, x):   # (..,3,H,W) raw -> normalised
        return x/s.sd.to(x.device).reshape(3, 1, 1)

# ---------------------------------------------------------------------------------- build
def unpack(x):
    """packed integers (x 1e4, most negative value = missing) -> float32 with NaN"""
    return np.where(x == np.iinfo(x.dtype).min, np.nan, x.astype(np.float32)*1e-4).astype(np.float32)

def assemble(reg, last=None):
    """raw chunks -> continuous daily arrays (T,3,H,W) = (sla, u, v).
    The near-real-time product has currents only from 2019-03-15; before that day the delayed-time product is used.
    src: 0 delayed-time product (oceanwatch.pifsc.noaa.gov noaa_sla_dt);
         1 near-real-time product, original daily files (STAR file share) or the West Coast ERDDAP node;
         2 near-real-time product, CoastWatch central ERDDAP node (same values);
         3 absent at the source, gap of at most 5 days, filled by linear interpolation in time; 4 absent, longer gap (never used)."""
    recs = {}; chk = []; cmp = []
    def gone(x): return (x == np.iinfo(x.dtype).min).mean() > 0.9
    def put(d, k, x, code):
        if gone(x): return
        r = recs.setdefault(d, [code, None, None, None])
        if r[k] is None: r[k] = x; r[0] = max(r[0], code)
        else: chk.append(float(np.mean(np.nan_to_num(unpack(r[k]), nan=9.) != np.nan_to_num(unpack(x), nan=9.))))
    def ok(z): return z['sla'].shape[1:] == (H, W) and abs(z['lat'][0]-LAT0) < 1e-6 and abs(z['lon'][0]-REGIONS[reg]['lon0']) < 1e-6
    for kind, code in (('star', 1), ('nrt', 1), ('cw', 2), ('fill', 2)):
        for f in sorted(glob.glob(f'{RAW}/{kind}_{reg}_*.npz')):
            z = dict(np.load(f)); assert ok(z), f; ts = z['time_sla'] if 'time_sla' in z else z['time']; tu = z['time_uv'] if 'time_uv' in z else z['time']
            for i, t in enumerate(ts): put(int(t)//86400, 1, z['sla'][i], code)
            for i, t in enumerate(tu): put(int(t)//86400, 2, z['u'][i], code); put(int(t)//86400, 3, z['v'][i], code)
    recs = {d: r for d, r in recs.items() if all(x is not None for x in r[1:]) and (last is None or d <= last)}
    for f in sorted(glob.glob(f'{RAW}/dt_{reg}_*.npz')):
        z = dict(np.load(f)); assert ok(z), f
        for i, t in enumerate(z['time']):
            d = int(t)//86400
            if d not in recs: recs[d] = [0, z['sla'][i], z['u'][i], z['v'][i]]
            elif d % 5 == 0:                                         # overlap of the two products: keep difference statistics of every 5th day
                x = [unpack(q) for q in recs[d][1:]]; y = [unpack(z[k][i]) for k in ('sla', 'u', 'v')]
                cmp.append([float(np.sqrt(np.nanmean((x[k]-y[k])**2))) for k in range(3)] + [float(np.sqrt(np.nanmean(x[k]**2))) for k in range(3)])
    d0, d1 = min(recs), max(recs); T = d1-d0+1; fld = np.full((T, 3, H, W), np.nan, np.float32); src = np.full(T, 4, np.int8)
    for d, r in recs.items():
        for k in range(3): fld[d-d0, k] = unpack(r[k+1])
        src[d-d0] = r[0]
    have = np.where(src != 4)[0]
    for t in np.where(src == 4)[0]:
        a = have[have < t].max(); b = have[have > t].min()
        if b - a <= 6: w = (t-a)/(b-a); fld[t] = (1-w)*fld[a] + w*fld[b]; src[t] = 3
        else: fld[t] = fld[a]                                    # placeholder, windows touching these days are excluded everywhere
    return np.arange(d0, d1+1), fld, src, dict(n_fields_two_sources=len(chk), mismatch_frac_mean=float(np.mean(chk)) if chk else None, mismatch_frac_max=float(np.max(chk)) if chk else None,
                                               dt_vs_nrt_days=len(cmp), dt_vs_nrt_rms_diff_sla_u_v=np.mean(cmp, 0)[:3].tolist() if cmp else None, nrt_rms_sla_u_v=np.mean(cmp, 0)[3:].tolist() if cmp else None)

def fill_gaps(fld, mask, usable):
    """Ocean cells that lack a value on single days (a missing swath in the daily field) get the value interpolated linearly in time
    between the nearest days that have one (searched up to 60 days away). In place. Returns the number of values filled."""
    T = fld.shape[0]; n = 0
    for k in range(3):
        fills = []
        for t in range(T):
            if not usable[t]: continue
            jj, ii = np.where(np.isnan(fld[t, k]) & mask)
            if len(jj) == 0: continue
            prev = np.full(len(jj), np.nan, np.float32); nxt = prev.copy(); dp = np.zeros(len(jj), np.float32); dn = dp.copy()
            for d in range(1, 61):
                if t-d >= 0: v = fld[t-d, k, jj, ii]; q = np.isnan(prev) & ~np.isnan(v); prev[q] = v[q]; dp[q] = d
                if t+d < T: v = fld[t+d, k, jj, ii]; q = np.isnan(nxt) & ~np.isnan(v); nxt[q] = v[q]; dn[q] = d
                if not (np.isnan(prev).any() or np.isnan(nxt).any()): break
            w = dp/np.maximum(dp + dn, 1); val = np.where(np.isnan(prev), nxt, np.where(np.isnan(nxt), prev, (1-w)*prev + w*nxt))
            fills.append((t, jj, ii, np.nan_to_num(val)))
        for t, jj, ii, val in fills: fld[t, k, jj, ii] = val; n += len(jj)
    return n

def build(last=None, labels=True):
    """last: ignore raw days after this date (a build up to the end of the validation year and a later build with the test years
    give identical training and validation arrays, masks and statistics, because all of these use training days only)."""
    os.makedirs(D, exist_ok=True); dev = 'cuda'; info = {}; tr_end = day_of(SPLITS['train'][1]); acc = np.zeros(5)      # sum sla, sum sla^2, n, sum uv'^2, n
    for reg in REGIONS:
        day, fld, src, chk = assemble(reg, day_of(last) if last else None); T = len(day); usable = src != 4; cnt = np.zeros((H, W)); CH = 256; trd = usable & (day <= tr_end)
        for i in range(0, T, CH): cnt += np.isnan(fld[i:i+CH][trd[i:i+CH]]).any(1).sum(0)
        frac = cnt/trd.sum(); mask = (frac <= 0.01); nfill = fill_gaps(fld, mask, usable)        # ocean = a value on at least 99% of the training days
        info[reg] = dict(days=int(T), first=str(np.datetime64(int(day[0]), 'D')), last=str(np.datetime64(int(day[-1]), 'D')),
                         n_dt=int((src == 0).sum()), n_nrt=int((src == 1).sum()), n_central=int((src == 2).sum()), n_interp=int((src == 3).sum()), n_longgap=int((src == 4).sum()),
                         interp_days=[str(np.datetime64(int(x), 'D')) for x in day[src == 3]], longgap=[str(np.datetime64(int(x), 'D')) for x in day[src == 4]][::max(1, int((src == 4).sum())-1)],
                         sources=chk,
                         ocean_cells=int(mask.sum()), never_valid=int((frac == 1).sum()), always_valid=int((frac == 0).sum()), missing_up_to_1pct_kept=int(((frac > 0) & (frac <= 0.01)).sum()),
                         missing_more_than_1pct_treated_as_land=int(((frac > 0.01) & (frac < 1)).sum()), values_filled_in_time=int(nfill), values_total=int(3*usable.sum()*mask.sum()))
        np.nan_to_num(fld, copy=False); fld *= mask.astype(np.float32); tr = (day <= tr_end) & usable; ti = np.where(tr)[0]
        clim = np.zeros((3, H, W)); var = np.zeros((2, H, W)); s1 = s2 = 0.0
        for i in range(0, len(ti), CH): x = fld[ti[i:i+CH]]; clim += x.sum(0); s1 += float(x[:, 0][:, mask].sum()); s2 += float((x[:, 0][:, mask].astype(np.float64)**2).sum())
        clim = (clim/len(ti)).astype(np.float32)
        for i in range(0, len(ti), CH): var += ((fld[ti[i:i+CH], 1:3] - clim[1:3]).astype(np.float64)**2).sum(0)
        eke = (0.5*var.sum(0)/len(ti)).astype(np.float32)
        def reg_coef(k):                                         # regression of the anomaly k days ahead on today's (pairs exactly k days apart)
            p = ti[np.isin(ti + k, ti)]; num = den = 0.0
            for i in range(0, len(p), CH):
                a0 = fld[p[i:i+CH], 1:3] - clim[1:3]; a1 = fld[p[i:i+CH] + k, 1:3] - clim[1:3]; num += float((a0*a1).sum(dtype=np.float64)); den += float((a0*a0).sum(dtype=np.float64))
            return num/den
        rho = np.array([1.0] + [reg_coef(k) for k in range(1, TMAX+1)])
        # per product statistics (delayed-time versus near-real-time), for the provenance note
        for nm, code in (('dt', 0), ('nrt', 1)):
            sel = np.where(tr & (src == code))[0]
            if len(sel):
                q = sum(float((fld[sel[i:i+CH], 1:3].astype(np.float64)**2).sum(1)[:, mask].sum()) for i in range(0, len(sel), CH)); info[reg][f'rms_speed_{nm}'] = float(np.sqrt(q/(len(sel)*mask.sum())))
        acc += [s1, s2, len(ti)*mask.sum(), float(var[:, mask].sum()), 2*len(ti)*mask.sum()]
        np.save(f'{D}/fld_{reg}.npy', fld)
        np.savez(f'{D}/meta_{reg}.npz', day=day, src=src, mask=mask.astype(np.float32), clim=clim, eke=eke, rho=rho,
                 lat=LAT0 + DEG*np.arange(H), lon=REGIONS[reg]['lon0'] + DEG*np.arange(W), missing_frac=frac.astype(np.float32))
        info[reg]['rho'] = rho.tolist(); info[reg]['max_speed'] = float(max(np.sqrt((fld[i:i+CH, 1:3]**2).sum(1)).max() for i in range(0, T, CH)))
        print(reg, json.dumps(info[reg])[:1500], flush=True)
        if not labels: del fld; continue                         # the test-period metrics integrate the true currents themselves
        # ---- labels
        lab = np.lib.format.open_memmap(f'{D}/lab_{reg}.npy', mode='w+', dtype=np.int16, shape=(T, 2, 3, 2, H, W)); lab[:] = -32768
        Fg = torch.tensor(np.ascontiguousarray(fld[:, 1:3]), device=dev); oc = torch.tensor(mask.astype(np.float32), device=dev)[None, None]; X0 = grid(dev); del fld
        ts = [t for t in range(0, T-TMAX) if not ((src[t:t+TMAX+1] == 0).any() and (src[t:t+TMAX+1] != 0).any()) and not (src[t:t+TMAX+1] == 4).any()]; t0 = time.time(); val = np.zeros((2, 3))
        with torch.no_grad():
            for b in range(0, len(ts), 32):
                tb = ts[b:b+32]; V = torch.stack([Fg[t:t+TMAX+1] for t in tb]); m = true_maps(V, oc.expand(len(tb), -1, -1, -1))
                for di, (key, keyok) in enumerate((('bwd', 'bwd_ok'), ('fwd', 'fwd_ok'))):
                    for li, L in enumerate(LEADS):
                        dsp = ((m[key][L] - X0)*256).round().clamp(-32767, 32767); dsp[~m[keyok][L]] = -32768
                        lab[tb, di, li] = dsp.reshape(len(tb), H, W, 2).permute(0, 3, 1, 2).cpu().numpy().astype(np.int16); val[di, li] += float(m[keyok][L].float().sum())
                if b % 640 == 0: print(f'  labels {reg} {b}/{len(ts)} [{time.time()-t0:.0f}s]', flush=True)
        lab.flush(); info[reg]['valid_frac_of_ocean'] = (val/(len(ts)*mask.sum())).tolist(); del lab, Fg
    stats = dict(sd_sla=float(np.sqrt(acc[1]/acc[2] - (acc[0]/acc[2])**2)), sd_uv=float(np.sqrt(acc[3]/acc[4])), info=info, splits=SPLITS,
                 eval_box=EVAL_BOX, leads=LEADS, nsub=NSUB)
    json.dump(stats, open(f'{D}/stats.json', 'w'), indent=1); os.makedirs('/root/tnop/results/ocean', exist_ok=True)
    json.dump(stats, open('/root/tnop/results/ocean/data_stats' + ('_trainval' if last else '') + '.json', 'w'), indent=1); print('build done', flush=True)

if __name__ == '__main__':
    if sys.argv[1] == 'build': build(sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != 'all' else None, labels='nolabels' not in sys.argv)
