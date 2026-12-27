"""Check nature_package/ against the files it was made from (run after code/make_nature_package.py):
1 every value of every result JSON is in exactly one cell of its CSV tables, with the same value;
2 tables read back from disk hold the same values (60 files drawn at random);
3 the panel tables are identical to those written when the panels were drawn, and each image CSV equals the array shown;
4 small arrays read back from CSV equal the arrays (80 drawn at random)."""
import sys, os, json, csv, glob, random, collections, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import make_nature_package as M
os.chdir(M.ROOT)
R = 'results'; P = 'nature_package'
def leafvals(o, out):
    if M.is_sc(o): out.append(o)
    elif isinstance(o, dict):
        for v in o.values(): leafvals(v, out)
    else:
        for v in o: leafvals(v, out)
def norm(v):
    if v is None: return 'None'
    if isinstance(v, float) and math.isnan(v): return 'nan'
    return repr(v)
# 1. every value of every JSON is in exactly one cell, with the same value (multisets compared in memory)
bad = 0; nfile = 0; ntot = 0
files = sorted(glob.glob(R + '/**/*.json', recursive=True)); files = [f for f in files if '/logs_tnopgpu4/' not in f]
for f in files:
    o = json.load(open(f)); lv = []; leafvals(o, lv); T = M.Tables(); T.walk(o, '', {})
    cells = [r[c] for tb in T.t.values() for r in tb['rows'] for c in r if c not in tb['lead']]
    if collections.Counter(map(norm, lv)) != collections.Counter(map(norm, cells)): bad += 1; print('MISMATCH', f)
    nfile += 1; ntot += len(lv)
print(f'JSON files {nfile}, values {ntot}, files whose cells differ from their values: {bad}')
# 2. read back written tables of 60 random files and compare with the JSON values as text
random.seed(1); bad2 = 0; nchk = 0
for f in random.sample(files, 60):
    o = json.load(open(f)); lv = []; leafvals(o, lv); T = M.Tables(); T.walk(o, '', {})
    base = os.path.join(P, 'results_csv', os.path.relpath(f, R)[:-5]); got = collections.Counter(); used = {}
    for name, tb in T.t.items():
        fn = M.tname(name); used[fn] = used.get(fn, 0) + 1
        if used[fn] > 1: fn += f'_{used[fn]}'
        rows = list(csv.reader(open(f'{base}.{fn}.csv', newline=''))); head = rows[0]; nl = len(tb['lead'])
        assert head[:nl] == tb['lead'], (f, name)
        for r in rows[1:]:
            for c in r[nl:]:
                if c != '': got[c] += 1
    want = collections.Counter(str(v) for v in lv if v is not None and str(v) != '')
    if got != want: bad2 += 1; print('READBACK', f, list((want - got).items())[:3], list((got - want).items())[:3])
    nchk += sum(want.values())
print(f'read back 60 files, {nchk} values, files that differ: {bad2}')
# 3. images of the figures: CSV equals the array that was drawn
S = 'figs/source_data'; nimg = 0; worst = 0.0; nrow = 0
for fig in sorted(os.listdir(P + '/source_data')):
    d = os.path.join(P, 'source_data', fig)
    if not os.path.isdir(d): continue
    fm = {r[2]: r[5] for r in csv.reader(open(P + '/FIGURE_MAP.csv')) if r[0].replace(' ', '_') == fig}
    for pc in sorted(glob.glob(d + '/*.csv')):
        if '_image' in pc: continue
        base = fm[f'{fig}/{os.path.basename(pc)}']; a = list(csv.reader(open(pc, newline=''))); b = list(csv.reader(open(f'{S}/{base}.csv', newline='')))
        assert len(a) == len(b) and a[0] == b[0]; nrow += len(a) - 1
        for ra, rb in zip(a[1:], b[1:]):
            if ra[2] == 'image':
                x = np.loadtxt(os.path.join(d, ra[3]), delimiter=',', ndmin=2); y = np.load(f'{S}/{rb[3]}').astype(np.float64)
                assert x.shape == y.shape, (ra[3], x.shape, y.shape); m = np.isfinite(y); assert (np.isfinite(x) == m).all()
                sc = np.abs(y[m]).max() if m.any() and np.abs(y[m]).max() > 0 else 1.0; worst = max(worst, float(np.abs(x[m] - y[m]).max()/sc) if m.any() else 0.0); nimg += 1
                assert ra[:3] == rb[:3] and ra[4:] == rb[4:]
            else: assert ra == rb, (pc, ra, rb)
print(f'source data: {nrow} rows identical to the tables written at drawing time; {nimg} images, largest relative difference {worst:.1e}')
# 4. small arrays: CSV equals array (sample)
idx = [r for r in csv.reader(open(P + '/arrays_index.csv')) if r[6] and not r[1]]; random.seed(2); w = 0.0
for r in random.sample(idx, 80):
    a = np.load(r[0]); f = os.path.join(P, r[6])
    if a.dtype.kind == 'c': x = np.loadtxt(f.replace('.array.csv', '.array_re.csv'), delimiter=',', ndmin=1) + 1j*np.loadtxt(f.replace('.array.csv', '.array_im.csv'), delimiter=',', ndmin=1)
    else: x = np.loadtxt(f, delimiter=',', ndmin=1)
    y = np.asarray(a).reshape(x.shape); m = np.isfinite(y); sc = max(np.abs(y[m]).max(), 1e-300) if m.any() else 1.0; w = max(w, float(np.abs(x[m] - y[m]).max()/sc) if m.any() else 0.0)
print(f'small arrays: 80 of {len(idx)} read back, largest relative difference {w:.1e}')
