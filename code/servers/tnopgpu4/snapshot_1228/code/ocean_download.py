"""Download the ocean data (anonymous HTTP, no account) in chunks and pack each chunk losslessly.
Gridded: NOAA/NESDIS/STAR Laboratory for Satellite Altimetry multi-mission daily 0.25 deg sea-level anomaly (sla)
         and absolute geostrophic currents (MDT CNES/CLS 2013), served by NOAA CoastWatch ERDDAP nodes:
           nrt : coastwatch.pfeg.noaa.gov  nesdisSSH1day   (2017-02-13 .. present; sla, ugos, vgos)
           dt  : oceanwatch.pifsc.noaa.gov noaa_sla_dt     (2012-01-01 .. 2019-11-01; sla, currents_U, currents_V)
Drifters: NOAA Global Drifter Program 6-hourly quality-controlled positions (doi 10.25921/7ntx-z961),
          ERDDAP mirror osmc.noaa.gov drifter_6hour_qc (the AOML ERDDAP itself was not reachable).
The source values are multiples of 1e-4 (m, m/s); they are stored as int16 x 1e4 with -32768 for missing,
after checking that this is exact. One .npz per (product, region, chunk); a json manifest records every URL.
fill: single days that the West Coast node lacks, taken from the CoastWatch central node
      (coastwatch.noaa.gov noaacwBLENDEDsshDaily + noaacwBLENDEDNRTcurrentsDaily, the same product).
star: the original global daily files of the same product from the NOAA/NESDIS/STAR file share (2019-03-15 .. 2025-10-15 used),
      cut to the two boxes (python netCDF4 needed).
cw  : chunks of days from the central node for everything the West Coast node did not deliver (it stopped answering).
Keep at most 2 requests at a time per server.
usage: python ocean_download.py --out DIR --what nrt|dt|star|have|cw|fill|drifter [--workers 2]"""
import argparse, datetime as dt, glob, json, os, sys, time, zlib, urllib.request, urllib.parse, urllib.error, concurrent.futures as cf
import numpy as np

REGIONS = dict(gulf=dict(lat=(22.125, 49.875), lon=(-79.875, -32.125)),      # Gulf Stream extension, 112 x 192 cells
               kuro=dict(lat=(22.125, 49.875), lon=(132.125, 179.875)))      # Kuroshio extension
SRC = dict(nrt=dict(base='https://coastwatch.pfeg.noaa.gov/erddap/griddap/nesdisSSH1day', vars=('sla', 'ugos', 'vgos'), lon360=False,
                    t0='2017-02-13', t1=None),
           dt=dict(base='https://oceanwatch.pifsc.noaa.gov/erddap/griddap/noaa_sla_dt', vars=('sla', 'currents_U', 'currents_V'), lon360=True,
                   t0='2012-01-01', t1='2019-11-01'))
DRIFT = 'https://osmc.noaa.gov/erddap/tabledap/drifter_6hour_qc'
UA = {'User-Agent': 'python-urllib'}

def pack(x, fill):
    """float values that are multiples of 1e-4 -> int16 (or int32 if out of range) x 1e4, missing = most negative integer"""
    x = np.asarray(x, dtype=np.float64); bad = ~np.isfinite(x) | (x == fill) | (np.abs(x) > 30); q = np.round(np.where(bad, 0, x)*1e4)
    assert np.abs(q - np.where(bad, 0, x)*1e4).max() < 1e-5
    t = np.int16 if np.abs(q).max() < 32767 else np.int32
    return np.where(bad, np.iinfo(t).min, q).astype(t)

def fetch(url, dest, tries=8, timeout=900, gz=True):
    """download to dest; ERDDAP responses are requested gzip-compressed and inflated on the fly. 404 = absent, no retry."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=dict(UA, **({'Accept-Encoding': 'gzip'} if gz else {})))
            with urllib.request.urlopen(req, timeout=timeout) as r, open(dest + '.part', 'wb') as f:
                z = zlib.decompressobj(16 + zlib.MAX_WBITS) if r.headers.get('Content-Encoding') == 'gzip' else None
                while True:
                    b = r.read(1 << 18)
                    if not b: break
                    f.write(z.decompress(b) if z else b)
                if z: f.write(z.flush())
            os.replace(dest + '.part', dest); return True
        except urllib.error.HTTPError as e:
            if e.code == 404 and not gz: return False
            print(f'  retry {k+1} {os.path.basename(dest)}: HTTP {e.code}', flush=True); time.sleep(10 + 20*k)
        except Exception as e:
            print(f'  retry {k+1} {os.path.basename(dest)}: {type(e).__name__} {str(e)[:120]}', flush=True); time.sleep(10 + 20*k)
    return False

def time_axis(base, tries=20):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(base + '.csv?time', headers=UA), timeout=300) as r:
                L = r.read().decode().split('\n')[2:]
            return [x.strip() for x in L if x.strip()]
        except Exception as e:
            print(f'  time axis retry {k+1}: {type(e).__name__} {str(e)[:80]}', flush=True); time.sleep(30)
    raise RuntimeError('time axis not available: ' + base)

def grid_job(a, kind, reg, ts, te, idx):
    s = SRC[kind]; R = REGIONS[reg]; lo = [x + 360 if (s['lon360'] and x < 0) else x for x in R['lon']]
    name = f'{kind}_{reg}_{idx:03d}_{ts[:10]}_{te[:10]}'; out = f'{a.out}/{name}.npz'
    sel = f'[({ts}):1:({te})][({R["lat"][0]}):1:({R["lat"][1]})][({lo[0]}):1:({lo[1]})]'
    url = s['base'] + '.nc?' + ','.join(v + sel for v in s['vars'])
    if os.path.exists(out): return name, url, 'have'
    t = time.time(); nc = f'{a.out}/{name}.nc'
    if not fetch(url, nc): return name, url, 'FAILED'
    import netCDF4
    f = netCDF4.Dataset(nc); f.set_auto_mask(False); d = {}
    for v, key in zip(s['vars'], ('sla', 'u', 'v')):
        d[key] = pack(f[v][:], f[v].getncattr('_FillValue'))
    lon = np.asarray(f['longitude'][:], dtype=np.float64); lon = np.where(lon > 180, lon - 360, lon)
    np.savez_compressed(out, time=np.asarray(f['time'][:], dtype=np.int64), lat=np.asarray(f['latitude'][:], dtype=np.float64), lon=lon, **d)
    sz = os.path.getsize(nc); f.close(); os.remove(nc)
    print(f'{name}: {d["sla"].shape} {sz/1e6:.1f} MB in {time.time()-t:.0f}s -> {os.path.getsize(out)/1e6:.1f} MB', flush=True)
    return name, url, 'ok'

CW = 'https://coastwatch.noaa.gov/erddap/griddap/'      # central node: same product split in two datasets
def fill_job(a, reg, day):
    """one day from the CoastWatch central node (used for days absent on the West Coast node, plus a few
    overlap days to check that the two nodes serve identical values)"""
    R = REGIONS[reg]; name = f'fill_{reg}_{day[:10]}'; out = f'{a.out}/{name}.npz'
    sel = f'[({day}):1:({day})][({R["lat"][0]}):1:({R["lat"][1]})][({R["lon"][0]}):1:({R["lon"][1]})]'
    urls = [CW + 'noaacwBLENDEDsshDaily.nc?sla' + sel, CW + 'noaacwBLENDEDNRTcurrentsDaily.nc?u_current' + sel + ',v_current' + sel]
    if os.path.exists(out): return name, urls, 'have'
    import netCDF4
    d = {}
    for j, url in enumerate(urls):
        nc = f'{a.out}/{name}_{j}.nc'
        if not fetch(url, nc, tries=5, timeout=600): return name, urls, 'FAILED'
        f = netCDF4.Dataset(nc); f.set_auto_mask(False)
        for v, key in (('sla', 'sla'), ('u_current', 'u'), ('v_current', 'v')):
            if v not in f.variables: continue
            d[key] = pack(f[v][:], f[v].getncattr('_FillValue'))
        d['time'] = np.asarray(f['time'][:], dtype=np.int64); d['lat'] = np.asarray(f['latitude'][:], dtype=np.float64); d['lon'] = np.asarray(f['longitude'][:], dtype=np.float64)
        f.close(); os.remove(nc)
    np.savez_compressed(out, **d); print(name, 'ok', flush=True)
    return name, urls, 'ok'

def cw_job(a, reg, ts, te, idx):
    """a chunk of days from the CoastWatch central node: sea level and currents are two datasets with their own time axes"""
    R = REGIONS[reg]; name = f'cw_{reg}_{ts[:10]}_{te[:10]}'; out = f'{a.out}/{name}.npz'
    sel = f'[({ts}):1:({te})][({R["lat"][0]}):1:({R["lat"][1]})][({R["lon"][0]}):1:({R["lon"][1]})]'
    urls = [CW + 'noaacwBLENDEDsshDaily.nc?sla' + sel, CW + 'noaacwBLENDEDNRTcurrentsDaily.nc?u_current' + sel + ',v_current' + sel]
    if os.path.exists(out): return name, urls, 'have'
    import netCDF4
    d = {}; t = time.time()
    for j, url in enumerate(urls):
        nc = f'{a.out}/{name}_{j}.nc'
        if not fetch(url, nc, tries=6, timeout=900): return name, urls, 'FAILED'
        f = netCDF4.Dataset(nc); f.set_auto_mask(False)
        for v, key in ((('sla', 'sla'),) if j == 0 else (('u_current', 'u'), ('v_current', 'v'))): d[key] = pack(f[v][:], f[v].getncattr('_FillValue'))
        d['time_sla' if j == 0 else 'time_uv'] = np.asarray(f['time'][:], dtype=np.int64)
        d['lat'] = np.asarray(f['latitude'][:], dtype=np.float64); d['lon'] = np.asarray(f['longitude'][:], dtype=np.float64); f.close(); os.remove(nc)
    np.savez_compressed(out, **d); print(f'{name}: sla {d["sla"].shape} uv {d["u"].shape} in {time.time()-t:.0f}s -> {os.path.getsize(out)/1e6:.1f} MB', flush=True)
    return name, urls, 'ok'

import threading
H5LOCK = threading.Lock()
STAR = 'https://www.star.nesdis.noaa.gov/pub/socd/lsa/rads/sla/daily/nrt/sla'
def star_job(a, y, m):
    """one month of the original global daily files of the near-real-time product (NOAA/NESDIS/STAR file share), cut to the two boxes.
    The packed integers of the files (x 1e-4 m, m/s) are kept as they are."""
    import netCDF4
    outs = {reg: f'{a.out}/star_{reg}_{y}{m:02d}.npz' for reg in REGIONS}; urls = []
    if all(os.path.exists(o) for o in outs.values()): return f'star_{y}{m:02d}', urls, 'have'
    d = dt.date(y, m, 1); acc = {reg: dict(time=[], sla=[], u=[], v=[]) for reg in REGIONS}; t = time.time(); miss = []
    while d.month == m:
        if a.t0 <= d.isoformat() <= a.t1:
            d2 = d + dt.timedelta(days=1); url = f'{STAR}/{y}/rads_global_nrt_sla_{d:%Y%m%d}_{d2:%Y%m%d}_001.nc'; nc = f'{a.out}/star_{d:%Y%m%d}.nc'
            if fetch(url, nc, tries=5, timeout=120, gz=False):
              with H5LOCK:                                         # the HDF5 library is not thread-safe
                f = netCDF4.Dataset(nc); f.set_auto_maskandscale(False); lat = np.asarray(f['latitude'][:], dtype=np.float64); lon = np.asarray(f['longitude'][:], dtype=np.float64)
                tday = int(round(float(f['time'][0]))) + (dt.date(1950, 1, 1) - dt.date(1970, 1, 1)).days
                assert tday == (d - dt.date(1970, 1, 1)).days and abs(f['sla'].scale_factor - 1e-4) < 1e-12 and abs(f['ugos'].scale_factor - 1e-4) < 1e-12, url
                for reg, R in REGIONS.items():
                    j0 = int(round((R['lat'][0] - lat[0])/0.25)); i0 = int(round((R['lon'][0] - lon[0])/0.25)); sl = (0, slice(j0, j0+112), slice(i0, i0+192))
                    assert abs(lat[j0] - R['lat'][0]) < 1e-4 and abs(lon[i0] - R['lon'][0]) < 1e-4
                    x = np.asarray(f['sla'][sl]); x = np.where(x == f['sla']._FillValue, -32768, x).astype(np.int16)
                    acc[reg]['time'].append(tday*86400); acc[reg]['sla'].append(x)
                    for v, key in (('ugos', 'u'), ('vgos', 'v')):
                        x = np.asarray(f[v][sl]); acc[reg][key].append(np.where(x == f[v]._FillValue, np.iinfo(np.int32).min, x).astype(np.int32))
                f.close(); os.remove(nc); urls.append(url)
            else: miss.append(d.isoformat())
        d += dt.timedelta(days=1)
    for reg, R in REGIONS.items():
        if acc[reg]['time']:
            np.savez_compressed(outs[reg], time=np.array(acc[reg]['time'], dtype=np.int64), sla=np.stack(acc[reg]['sla']), u=np.stack(acc[reg]['u']), v=np.stack(acc[reg]['v']),
                                lat=R['lat'][0] + 0.25*np.arange(112), lon=R['lon'][0] + 0.25*np.arange(192))
    print(f'star {y}-{m:02d}: {len(urls)} days in {time.time()-t:.0f}s, absent: {miss}', flush=True)
    return f'star_{y}{m:02d}', dict(first=urls[0] if urls else None, n=len(urls), absent=miss), 'ok'

def drift_job(a, reg, y, m):
    R = REGIONS[reg]; name = f'drifter_{reg}_{y}{m:02d}'; out = f'{a.out}/{name}.csv'
    t0 = f'{y}-{m:02d}-01T00:00:00Z'; t1 = f'{y+(m == 12)}-{m % 12 + 1:02d}-01T00:00:00Z'
    q = ('ID,time,latitude,longitude,ve,vn,err_lat,err_lon,drogue_lost_date,typebuoy'
         f'&time>={t0}&time<{t1}&latitude>={R["lat"][0]-0.125}&latitude<={R["lat"][1]+0.125}'
         f'&longitude>={R["lon"][0]-0.125}&longitude<={R["lon"][1]+0.125}')
    url = DRIFT + '.csv?' + urllib.parse.quote(q, safe='&=,')
    if os.path.exists(out): return name, url, 'have'
    ok = fetch(url, out, tries=4, timeout=600)
    if ok: print(f'{name}: {os.path.getsize(out)/1e6:.2f} MB', flush=True)
    return name, url, 'ok' if ok else 'FAILED (or no rows)'

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--out', required=True); p.add_argument('--what', required=True)
    p.add_argument('--workers', type=int, default=4); p.add_argument('--chunk', type=int, default=60)
    p.add_argument('--y0', type=int, default=2023); p.add_argument('--y1', type=int, default=2025)
    p.add_argument('--t0', default='2017-02-13'); p.add_argument('--t1', default='2026-12-17'); p.add_argument('--regions', default='gulf,kuro')
    a = p.parse_args(); os.makedirs(a.out, exist_ok=True); jobs = []; REGIONS = {k: v for k, v in REGIONS.items() if k in a.regions.split(',')}
    with cf.ThreadPoolExecutor(a.workers) as ex:
        if a.what in SRC:
            s = SRC[a.what]; T = [t for t in time_axis(s['base']) if t[:10] >= s['t0'] and (s['t1'] is None or t[:10] <= s['t1'])]
            print(f'{a.what}: {len(T)} days {T[0]} .. {T[-1]}', flush=True)
            for i in range(0, len(T), a.chunk):
                for reg in REGIONS: jobs.append(ex.submit(grid_job, a, a.what, reg, T[i], T[min(i + a.chunk, len(T)) - 1], i//a.chunk))
        elif a.what == 'star':
            y, m = int(a.t0[:4]), int(a.t0[5:7])
            while f'{y}-{m:02d}' <= a.t1[:7]:
                jobs.append(ex.submit(star_job, a, y, m)); y, m = (y + (m == 12), m % 12 + 1)
        elif a.what == 'cw':
            # days of the near-real-time product not yet held as nrt_* chunks in --out (list written by --what have), in runs of <= chunk days
            T = [t for t in time_axis(CW + 'noaacwBLENDEDsshDaily') if a.t0 <= t[:10] <= a.t1]
            for reg in REGIONS:
                have = set(json.load(open(f'{a.out}/have_{reg}.json'))) if os.path.exists(f'{a.out}/have_{reg}.json') else set()
                need = [t for t in T if t[:10] not in have]; i = 0
                while i < len(need):
                    j = i
                    while j + 1 < len(need) and j + 1 - i < a.chunk and T.index(need[j+1]) == T.index(need[j]) + 1: j += 1
                    jobs.append(ex.submit(cw_job, a, reg, need[i], need[j], i)); i = j + 1
            print('cw chunks:', len(jobs), flush=True)
        elif a.what == 'have':
            # days of the near-real-time product already held with currents, from every source (used by --what cw to fetch only the rest)
            for reg in REGIONS:
                days = set()
                for kind in ('nrt', 'star', 'cw', 'fill'):
                    for f in glob.glob(f'{a.out}/{kind}_{reg}_*.npz'):
                        z = np.load(f); u = z['u']; tu = z['time_uv'] if 'time_uv' in z else z['time']; ts = z['time_sla'] if 'time_sla' in z else z['time']
                        good = {int(t)//86400 for i, t in enumerate(tu) if (u[i] != np.iinfo(u.dtype).min).mean() > 0.1} & {int(t)//86400 for t in ts}
                        days |= {str(np.datetime64(d, 'D')) for d in good}
                json.dump(sorted(days), open(f'{a.out}/have_{reg}.json', 'w')); print(reg, len(days), 'days held', flush=True)
        elif a.what == 'fill':
            have = set(time_axis(SRC['nrt']['base'])); c1 = set(time_axis(CW + 'noaacwBLENDEDsshDaily')); c2 = set(time_axis(CW + 'noaacwBLENDEDNRTcurrentsDaily'))
            days = sorted(t for t in (c1 & c2) - have if '2017-02-13' <= t[:10] <= '2026-12-02') + ['2018-01-01T00:00:00Z', '2022-07-01T00:00:00Z', '2025-07-01T00:00:00Z']
            print('fill days:', [d[:10] for d in days], flush=True)
            for reg in REGIONS:
                for day in days: jobs.append(ex.submit(fill_job, a, reg, day))
        else:
            for reg in REGIONS:
                for y in range(a.y0, a.y1 + 1):
                    for m in range(1, 13):
                        if (y, m) <= (2025, 6): jobs.append(ex.submit(drift_job, a, reg, y, m))        # the mirror ends on 2025-06-18
        res = []
        for j in jobs:
            try: res.append(j.result())
            except Exception as e: print('job error', repr(e)[:300], flush=True)
    man = f'{a.out}/manifest_{a.what}.json'; old = json.load(open(man)) if os.path.exists(man) else {}
    old.update({n: dict(url=u, status=st, fetched=dt.datetime.utcnow().strftime('%Y-%m-%d')) for n, u, st in res if st != 'have' or n not in old}) if res else None
    json.dump(old, open(man, 'w'), indent=0)
    print('done', a.what, {st: sum(r[2] == st for r in res) for st in set(r[2] for r in res)}, flush=True)
