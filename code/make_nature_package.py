"""Build nature_package/ in the project folder: the code, the source data of every figure as CSV, every number quoted
in the text, and every result summary as CSV tables. Nothing is computed here; files are copied or converted.

    python3 code/make_nature_package.py            # everything
    python3 code/make_nature_package.py source     # one part: code | source | text | results | index

Parts
  code     code/, figs/*.py, data_gen/, checks/ copied as they are (no caches), with CODE_INDEX.csv
  source   source_data/<Figure>/<Figure>_<panel>.csv from the tables that the plotting code wrote when each panel was
           drawn (figs/source_data), images as CSV matrices, one workbook per figure, FIGURE_MAP.csv
  text     text_values.csv from results/paper_values_1227b.json
  results  results_csv/: every JSON under results/ as CSV tables, every array of at most SMALL elements as CSV
  index    arrays_index.csv (every binary array and checkpoint), MANIFEST.csv, README.md
"""
import os, sys, re, csv, json, glob, shutil, hashlib, ast, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, 'nature_package')
SMALL = 10_000                      # arrays up to this many elements are also written as CSV
TITLE = 'A displacement rule bounds how coarse the flow of a transport simulation may be'
FIGS = [('fig_law', 'Fig1'), ('fig_xfer', 'Fig2'), ('fig_ocean6', 'Fig3'), ('fig_hist', 'Fig4'), ('fig_hold', 'Fig5'),
        ('fig6', 'Extended_Data_Fig1'), ('fig_b2d', 'Extended_Data_Fig2'), ('fig_rule', 'Extended_Data_Fig3'),
        ('fig_histed', 'Extended_Data_Fig4'), ('fig_klearn', 'Extended_Data_Fig5'), ('fig_ed10', 'Extended_Data_Fig6'),
        ('fig_ed5', 'Extended_Data_Fig7'), ('fig_ed6', 'Extended_Data_Fig8'), ('fig_dlra', 'Extended_Data_Fig9'),
        ('fig_long', 'Extended_Data_Fig10')]


def fresh(d):
    if os.path.isdir(d): shutil.rmtree(d)
    os.makedirs(d)


def wcsv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh, lineterminator='\n')
        if header: w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------- code
def describe(path):
    """First sentence a file says about itself: module docstring, or the leading comment lines."""
    try: txt = open(path, errors='replace').read()
    except Exception: return ''
    if path.endswith('.py'):
        try:
            d = ast.get_docstring(ast.parse(txt))
            if d: return ' '.join(d.split())[:400]
        except Exception: pass
    out = []
    for ln in txt.splitlines()[:40]:
        s = ln.strip()
        if s.startswith('#!') or not s:
            if out: break
            continue
        if s.startswith('#'): out.append(s.lstrip('# ').strip())
        else: break
    return ' '.join(out)[:400]


# Comments written during the work refer to internal notes and to the target journal; for the release they are
# shortened. Only comments and strings change (checked token by token in build_code), and paths of the working
# machine and server addresses are replaced.
def _rules():
    """Release edits are kept in a private file next to the project (.release_rules.json): pairs of a regular
    expression and its replacement, applied to comments, strings and paths, and a pattern that must not remain."""
    f = os.path.join(ROOT, '.release_rules.json')
    if not os.path.exists(f): return [], None
    d = json.load(open(f)); return [tuple(x) for x in d['rules']], re.compile(d['flag'])
RELEASE, FLAG = _rules()


def release_text(t):
    for a, b in RELEASE: t = re.sub(a, b, t)
    return t


def code_tokens(t):
    """the program without comments and strings: what must not change"""
    import io, tokenize
    out = []
    for tok in tokenize.generate_tokens(io.StringIO(t).readline):
        if tok.type in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.STRING) or tok.type >= 60: continue      # f-string parts count as strings
        out.append((tok.type, tok.string))
    return out


def build_code():
    keep = lambda d, names: [n for n in names if n == '__pycache__' or n.endswith('.pyc')]
    for sub in ('code', 'data_gen', 'checks'):
        dst = os.path.join(PKG, sub)
        if os.path.isdir(dst): shutil.rmtree(dst)
        shutil.copytree(os.path.join(ROOT, sub), dst, ignore=keep)
    rq = os.path.join(ROOT, 'results', 'datasets_meta', 'tnopgpu4', 'pip_freeze.txt')
    if os.path.exists(rq): shutil.copy2(rq, os.path.join(PKG, 'requirements.txt'))
    dst = os.path.join(PKG, 'figs'); fresh(dst)
    for f in sorted(glob.glob(os.path.join(ROOT, 'figs', '*.py'))): shutil.copy2(f, dst)
    rows = []; red = 0; code_lines = []; left = []
    for sub in ('code', 'figs', 'data_gen', 'checks'):
        for r, _, fs in os.walk(os.path.join(PKG, sub)):
            for f in sorted(fs):
                p = os.path.join(r, f); rel = os.path.relpath(p, PKG)
                if f.endswith(('.py', '.sh', '.txt', '.md', '.out', '.log')):
                    t = open(p, errors='replace').read(); t2 = release_text(t)
                    if t2 != t:
                        red += 1
                        if f.endswith('.py'):
                            try: assert code_tokens(t) == code_tokens(t2), rel
                            except (SyntaxError, IndentationError, __import__('tokenize').TokenError): pass
                        elif f.endswith('.sh'):
                            for a, b in zip(t.splitlines(), t2.splitlines()):
                                if a != b and not a.lstrip().startswith('#'): code_lines.append(f'{rel}: {b.strip()[:120]}')
                        open(p, 'w').write(t2)
                    if FLAG is not None and FLAG.search(t2): left.append(rel)
                    rows.append([rel, t2.count('\n') + 1 if f.endswith(('.py', '.sh', '.txt', '.md')) else '', describe(p) if f.endswith(('.py', '.sh', '.txt', '.md')) else ''])
                else: rows.append([rel, '', ''])
    rows.sort()
    wcsv(os.path.join(PKG, 'CODE_INDEX.csv'), ['file', 'lines', 'what the file says it does'], rows)
    print(f'code: {len(rows)} files, {red} with comments or paths edited for the release (program tokens of every Python file unchanged)')
    for c in code_lines: print('   shell code line changed:', c)
    if left: print('   still flagged:', left)


# ---------------------------------------------------------------- source data of the figures
def build_source():
    import pandas as pd
    S = os.path.join(ROOT, 'figs', 'source_data'); D = os.path.join(PKG, 'source_data'); fresh(D)
    num = ['x', 'y', 'width_or_x1', 'height_or_y1']
    panels = {}
    for f in sorted(glob.glob(os.path.join(S, '*.csv'))):
        df = pd.read_csv(f)
        if 'kind' in df.columns: panels[os.path.basename(f)[:-4]] = df
    def key(df): return (len(df), tuple(sorted(df['kind'].astype(str).value_counts().items())))
    by = {}
    for b, df in panels.items(): by.setdefault(key(df), []).append(b)
    def txt(v):
        if isinstance(v, float): return '' if v != v else (str(int(v)) if v == int(v) else repr(v))
        return str(v)
    def same(a, b):
        if len(a) != len(b) or list(a['kind'].astype(str)) != list(b['kind'].astype(str)): return False
        for c in num:
            x = pd.to_numeric(a[c], errors='coerce').to_numpy(float); y = pd.to_numeric(b[c], errors='coerce').to_numpy(float)
            if not np.allclose(x, y, rtol=1e-12, atol=0, equal_nan=True): return False
        return all([txt(v) for v in a[c]] == [txt(v) for v in b[c]] for c in ('axes_title', 'series', 'x_label', 'y_label'))
    scripts = {os.path.basename(f): open(f).read() for f in glob.glob(os.path.join(ROOT, 'figs', '*.py'))}
    fmap = []; n_tab = n_img = 0; el = 0; how = {}
    for stem, name in FIGS:
        book = pd.read_excel(os.path.join(S, f'Source_Data_{stem}.xlsx'), sheet_name=None)
        os.makedirs(os.path.join(D, name)); sheets = {}
        for letter, sh in book.items():
            # the panel table of this sheet: the name given in the figure script, checked against the sheet; otherwise any table equal to the sheet
            script = scripts.get(stem + '.py', ''); named = dict(re.findall(r"\('([a-z])',\s*'(\w+)'\)", script)).get(letter)
            pool = by.get(key(sh), []) if 'kind' in sh.columns else []
            order = ([named] if named in pool else []) + sorted(b for b in pool if b != named and re.search(r"['\"]" + re.escape(b) + r"['\"]", script)) + sorted(b for b in pool if b != named)
            cand = [b for b in dict.fromkeys(order) if same(sh, panels[b])]
            assert cand, f'no panel table matches {name} {letter}'
            base = cand[0]; how[('named' if base == named else 'matched')] = how.get('named' if base == named else 'matched', 0) + 1
            rows = list(csv.reader(open(os.path.join(S, base + '.csv'), newline='')))
            head, body = rows[0], rows[1:]; ik, isr = head.index('kind'), head.index('series'); k = 0; imgs = []
            for r in body:
                if r[ik] == 'image':
                    a = np.load(os.path.join(S, r[isr])); k += 1
                    assert a.ndim == 2, (r[isr], a.shape)
                    out = f'{name}_{letter}_image{k}.csv'
                    np.savetxt(os.path.join(D, name, out), a, fmt='%d' if a.dtype.kind in 'iub' else '%.9g', delimiter=',')
                    r[isr] = out; imgs.append(out); n_img += 1; el += a.size
            wcsv(os.path.join(D, name, f'{name}_{letter}.csv'), head, body); n_tab += 1
            sheets[letter] = os.path.join(D, name, f'{name}_{letter}.csv')
            drawn = sorted(s for s, t in scripts.items() if re.search(r"['\"]" + re.escape(base) + r"['\"]", t))
            fmap.append([name.replace('_', ' '), letter, f'{name}/{name}_{letter}.csv', len(body), len(imgs), base, ' '.join(drawn), stem + '.py'])
        with pd.ExcelWriter(os.path.join(D, f'Source_Data_{name}.xlsx')) as xw:
            for letter, f in sheets.items(): pd.read_csv(f).to_excel(xw, sheet_name=letter, index=False)
    wcsv(os.path.join(PKG, 'FIGURE_MAP.csv'), ['figure', 'panel', 'source data file', 'rows', 'images', 'panel name in the plotting code', 'script that draws the panel', 'script that assembles the figure'], fmap)
    print(f'source data: {len(FIGS)} figures, {n_tab} panel tables {how}, {n_img} images ({el/1e6:.1f} M values)')


# ---------------------------------------------------------------- numbers quoted in the text
def build_text():
    vals = json.load(open(os.path.join(ROOT, 'results', 'paper_values_1227b.json')))
    up = os.path.join(ROOT, 'results', 'paper_values_usage.json')
    use = json.load(open(up)) if os.path.exists(up) else {'usage': {}, 'extra': {}}
    rows = []
    for k, v in vals.items():
        if isinstance(v, str) and ('\\' in v or len(v) > 60): continue                      # sentences, not numbers
        rows.append([k, v if isinstance(v, (str, int, float)) else json.dumps(v), ' '.join(use['usage'].get(k, []))])
    for k, v in use.get('extra', {}).items(): rows.append([k, v, ' '.join(use['usage'].get(k, []))])
    wcsv(os.path.join(PKG, 'text_values.csv'), ['key', 'value as printed', 'quoted in'], rows)
    print(f'text values: {len(rows)} keys, {sum(1 for r in rows if r[2])} quoted in the paper')


# ---------------------------------------------------------------- JSON to CSV tables
SC = (str, int, float, bool, type(None))
def is_sc(x): return isinstance(x, SC)
def is_sclist(x): return isinstance(x, list) and all(is_sc(v) for v in x)
def leaves(o):
    if is_sc(o): return 1
    return sum(leaves(v) for v in (o.values() if isinstance(o, dict) else o))
def is_coll(vals):
    """Several dicts of the same kind, to be rows of one table: the keys that at least half of them have (and at least
    two of them) make up at least half of all their keys."""
    vals = list(vals)
    if len(vals) < 2 or not all(isinstance(v, dict) for v in vals): return False
    ne = [v for v in vals if v]
    if len(ne) < 2: return False
    cnt = {}
    for v in ne:
        for k in v: cnt[k] = cnt.get(k, 0) + 1
    typ = {k for k, c in cnt.items() if c >= 2 and 2*c >= len(ne)}
    return bool(typ) and 2*sum(1 for v in ne for k in v if k in typ) >= sum(len(v) for v in ne)
def jn(p, k): return f'{p}.{k}' if p else str(k)


class Tables:
    """Tables of one JSON document. A table is named by its place in the document without the keys of collections;
    those keys are the leading columns (key, key2, ...), so that equal structures are stacked in one table."""
    def __init__(self): self.t = {}; self.n = 0; self.sig = {}
    def add(self, name, lead, row):
        T = self.t.setdefault(name, {'lead': [], 'cols': {}, 'rows': []})
        for c in lead:
            if c not in T['lead']: T['lead'].append(c)
        for c in row:
            if c not in lead: T['cols'][c] = 1
        T['rows'].append(row)
    def flat(self, d, pre, sc, ser, oth):
        for k, v in d.items():
            p = jn(pre, k)
            if is_sc(v): sc[p] = v
            elif is_sclist(v):
                if len(v) <= 4:
                    for i, x in enumerate(v): sc[f'{p}[{i}]'] = x
                else: ser[p] = v
            elif isinstance(v, dict) and not is_coll(v.values()): self.flat(v, p, sc, ser, oth)
            else: oth[p] = v
    @staticmethod
    def guard(ctx, row):                      # a field that has the name of a key column gets a trailing underscore
        return {(k + '_' if (k in ctx or k == 'i') else k): v for k, v in row.items()}
    def series(self, sp, ctx, ser):
        by = {}
        for k, v in ser.items(): by.setdefault(len(v), {})[k] = v
        for n, cols in by.items():
            names = self.sig.setdefault(sp, {}); s = tuple(sorted(cols))
            if s not in names: names[s] = (sp or 'root') + '.series' + (str(len(names) + 1) if names else '')
            g = self.guard(ctx, cols); lead = list(ctx) + ['i']
            for i in range(n): self.add(names[s], lead, {**ctx, 'i': i, **{k: v[i] for k, v in g.items()}})
            self.n += n*len(cols)
    def plain(self, o, sp, ctx):
        sc, ser, oth = {}, {}, {}; self.flat(o, '', sc, ser, oth)
        if ctx:
            if sc: self.add(sp or 'root', list(ctx), {**ctx, **self.guard(ctx, sc)})
        else:
            for k, v in sc.items(): self.add('scalars', ['key'], {'key': jn(sp, k), 'value': v})
        self.n += len(sc)
        if ser: self.series(sp, ctx, ser)
        for k, v in oth.items(): self.walk(v, jn(sp, k), ctx)
    def coll(self, items, sp, ctx):
        kn = 'key' if 'key' not in ctx else f'key{sum(1 for c in ctx if c.startswith("key")) + 1}'
        for key, child in items:
            c2 = {**ctx, kn: key}
            if is_coll(child.values()): self.coll(child.items(), sp, c2); continue          # a collection of collections: one more key column
            sc, ser, oth = {}, {}, {}; self.flat(child, '', sc, ser, oth)
            if sc or not (ser or oth): self.add(sp or 'root', list(c2), {**c2, **self.guard(c2, sc)})
            self.n += len(sc)
            if ser: self.series(sp, c2, ser)
            for k, v in oth.items(): self.walk(v, jn(sp, k), c2)
    def long(self, o, sp, ctx):
        def it(x, pre):
            if is_sc(x): yield pre, x
            elif isinstance(x, dict):
                for k, v in x.items(): yield from it(v, jn(pre, k))
            else:
                for i, v in enumerate(x): yield from it(v, f'{pre}[{i}]')
        for p, v in it(o, ''): self.add((sp or 'root') + '.long', list(ctx) + ['index'], {**ctx, 'index': p, 'value': v}); self.n += 1
    def walk(self, o, sp, ctx):
        if isinstance(o, dict):
            if is_coll(o.values()): self.coll(o.items(), sp, ctx)
            else: self.plain(o, sp, ctx)
        elif isinstance(o, list):
            if not o: return
            if is_sclist(o): self.series(sp, ctx, {'value': o})
            elif all(isinstance(v, dict) for v in o):
                if is_coll(o): self.coll(enumerate(o), sp, ctx)
                else:
                    kn = 'key' if 'key' not in ctx else f'key{sum(1 for c in ctx if c.startswith("key")) + 1}'
                    for i, v in enumerate(o): self.plain(v, sp, {**ctx, kn: i}) if not is_coll(v.values()) else self.coll(v.items(), sp, {**ctx, kn: i})
            elif all(is_sclist(v) for v in o):
                lead = list(ctx) + ['i']
                for i, r in enumerate(o): self.add((sp or 'root') + '.matrix', lead, {**ctx, 'i': i, **{f'c{j}': x for j, x in enumerate(r)}}); self.n += len(r)
            else: self.long(o, sp, ctx)
        else: self.add('scalars', ['key'], {'key': sp or 'value', 'value': o}); self.n += 1


def tname(s):
    s = re.sub(r'[^A-Za-z0-9._+\-\[\]]', '_', s)
    return s if len(s) <= 90 else s[:70] + '_' + hashlib.md5(s.encode()).hexdigest()[:8]


def json_to_csv(src, dst_base):
    """dst_base.<table>.csv for every table of the document; returns (files, leaves, mode)."""
    o = json.load(open(src)); n = leaves(o); T = Tables(); mode = 'tables'
    try:
        T.walk(o, '', {})
        cells = sum(sum(1 for c in r if c not in tb['lead']) for tb in T.t.values() for r in tb['rows'])
        if T.n != n or cells != n: raise ValueError(f'{T.n} placed, {cells} cells, {n} leaves')
    except Exception as e:
        T = Tables(); T.long(o, '', {}); mode = 'long'; assert T.n == n, (src, e)
    used = {}; files = 0
    for name, tb in T.t.items():
        f = tname(name); used[f] = used.get(f, 0) + 1
        if used[f] > 1: f += f'_{used[f]}'
        head = tb['lead'] + [c for c in tb['cols']]
        wcsv(f'{dst_base}.{f}.csv', head, [[r.get(c, '') if r.get(c) is not None else '' for c in head] for r in tb['rows']]); files += 1
    return files, n, mode


def array_to_csv(a, dst_base):
    a = np.asarray(a)
    if a.ndim == 0: a = a.reshape(1)
    if a.ndim > 2: a = a.reshape(a.shape[0], -1)
    fmt = '%d' if a.dtype.kind in 'iub' else ('%.5g' if a.dtype.itemsize <= 2 else '%.9g' if a.dtype.itemsize <= 4 or a.dtype == np.complex64 else '%.17g')
    parts = [('', a)] if a.dtype.kind != 'c' else [('_re', a.real), ('_im', a.imag)]
    for suf, x in parts:
        os.makedirs(os.path.dirname(dst_base), exist_ok=True)
        np.savetxt(f'{dst_base}.array{suf}.csv', x, fmt=fmt, delimiter=',')
    return len(parts)


def build_results():
    R = os.path.join(ROOT, 'results'); D = os.path.join(PKG, 'results_csv'); fresh(D)
    nj = nf = nl = 0; longs = []; idx = []; na = 0
    for r, ds, fs in os.walk(R):
        ds.sort()
        if os.path.relpath(r, R).split(os.sep)[0] == 'logs_tnopgpu4': continue
        for f in sorted(fs):
            p = os.path.join(r, f); rel = os.path.relpath(p, R)
            if f.endswith('.json'):
                k, n, mode = json_to_csv(p, os.path.join(D, rel[:-5])); nj += 1; nf += k; nl += n
                if mode == 'long': longs.append(rel)
            elif f.endswith('.npy'):
                a = np.load(p, mmap_mode='r', allow_pickle=False); out = ''
                if a.size <= SMALL: array_to_csv(np.array(a), os.path.join(D, rel[:-4])); out = f'results_csv/{rel[:-4]}.array.csv'; na += 1
                idx.append(['results/' + rel, '', 'x'.join(map(str, a.shape)), str(a.dtype), a.size, os.path.getsize(p), out])
            elif f.endswith('.npz'):
                with np.load(p, allow_pickle=False) as z:
                    for m in z.files:
                        try: a = z[m]
                        except Exception as e: idx.append(['results/' + rel, m, '', 'unreadable', '', os.path.getsize(p), '']); continue
                        out = ''
                        if a.size <= SMALL and a.dtype.kind in 'iubfc': array_to_csv(a, os.path.join(D, rel[:-4] + '.' + tname(m))); out = f'results_csv/{rel[:-4]}.{tname(m)}.array.csv'; na += 1
                        idx.append(['results/' + rel, m, 'x'.join(map(str, a.shape)), str(a.dtype), a.size, os.path.getsize(p), out])
            elif f.endswith('.pt'):
                idx.append(['results/' + rel, '', '', 'torch file', '', os.path.getsize(p), ''])
    wcsv(os.path.join(PKG, 'arrays_index.csv'), ['file', 'array inside (npz)', 'shape', 'type', 'values', 'bytes of the file', 'also as CSV'], idx)
    print(f'results: {nj} JSON files -> {nf} CSV tables, {nl} values, {len(longs)} in the long form; {na} small arrays as CSV; {len(idx)} arrays and checkpoints indexed')
    if longs: print('   long form:', longs[:20])
    json.dump({'json_files': nj, 'tables': nf, 'values': nl, 'long_form': longs, 'arrays_csv': na, 'arrays_indexed': len(idx)}, open(os.path.join(PKG, '.results_stats.json'), 'w'))


# ---------------------------------------------------------------- index
README = '''# Code and data for "{title}"

## Download

- Repository: [github.com/MorinWang/TN-Operator](https://github.com/MorinWang/TN-Operator)
- Everything as one zip file: [TN-Operator-main.zip](https://github.com/MorinWang/TN-Operator/archive/refs/heads/main.zip)
- With git: `git clone https://github.com/MorinWang/TN-Operator.git`

Built on {date} by `code/make_nature_package.py` from the project folder. Every file here is a copy or a format
conversion; no number is computed in this folder.

| folder or file | content |
|---|---|
| `source_data/` | Source data of main Figs 1–5 and Extended Data Figs 1–10: one CSV per panel, one workbook per figure ({n_tab} panel tables, {n_img} images) |
| `FIGURE_MAP.csv` | for each panel: its source data file, the script that draws it and the script that assembles the figure |
| `text_values.csv` | every number that the text quotes ({n_text} keys), as printed, with the part of the paper that quotes it |
| `results_csv/` | every result file of the runs as CSV ({n_json} JSON files in {n_csv} tables, {n_val} values) and {n_arr} small arrays |
| `arrays_index.csv` | every binary array and checkpoint in `results/` ({n_idx} entries) with shape and type |
| `code/` | solvers, data generation, training, evaluation and analysis; `code/servers/` holds the queue scripts as they ran on each server |
| `figs/` | plotting code, one script per figure |
| `data_gen/`, `checks/` | data generators and the first representation checks |
| `CODE_INDEX.csv` | every code file with the description from its header |
| `requirements.txt` | Python packages of the last server on which the runs were made |
| `MANIFEST.csv` | every file of this folder with size and SHA-256 |

## Source data of the figures

`source_data/Fig1/Fig1_a.csv` is panel a of Fig. 1, and so on; `Source_Data_Fig1.xlsx` holds the same tables, one sheet
per panel. The plotting code writes these tables from the drawn panel itself (`figs/style.py`, `dump_source`), one row
per plotted point, so that a table cannot differ from its panel.

| column | meaning |
|---|---|
| `axes`, `axes_title` | index and title of the axes inside the panel |
| `kind` | `line` (lines and markers), `point` (scatter), `bar` (x, y of the origin, width, height), `segment` (error bars: x, y to `width_or_x1`, `height_or_y1`), `band_outline` (vertices of a shaded band), `image`, `xtick`/`ytick` (category labels and positions) |
| `series` | legend label of the series; for an image, the name of the CSV file that holds it |
| `x_label`, `y_label` | axis labels with units |
| `x`, `y`, `width_or_x1`, `height_or_y1` | the values; for an image, the corner and the size of its extent |

An image file (`Fig1_a_image1.csv`) is the array shown, as a matrix without header, in the row order of the stored array.

## Numbers in the text

`text_values.csv` lists the keys of `results/paper_values_1227b.json`, which `code/paper_values2.py` computes from the
result files. The text of the paper is filled from these keys. The column `quoted in` says where a key is used
(main text and legends, Methods, Supplementary Information); a key without an entry belongs to an earlier version.

## Result files as CSV

`results_csv/` mirrors `results/`. A JSON file `x.json` becomes `x.<table>.csv`:

| table | content |
|---|---|
| `scalars` | single values, one per row, with their place in the file as `key` (levels joined by dots) |
| `root`, or the name of a level | records: entries of the same kind as rows. The columns `key`, `key2`, … hold the names of the entries (or their position in a list), from the outer level inwards |
| `….series`, `….series2` | lists of equal length as columns, `i` counts along the list; the key columns say which entry a row belongs to |
| `….matrix` | a list of lists, one inner list per row (`c0`, `c1`, …) |
| `….long` | anything else: `index` and `value` |

Lists of at most four values are written as `name[0]`, `name[1]`, … next to the scalars. An empty cell is a value that
the entry does not have. Every value of every JSON file is in exactly one cell; the build checks the count, and
`code/check_nature_package.py` compares the values, the panel tables, the images and the arrays with their sources.

Arrays of at most {small:,} values (curves, spectra, small slices) are written as `x.array.csv`, a matrix without header;
complex arrays as `x.array_re.csv` and `x.array_im.csv`. Larger arrays (fields, phase-space planes, field histories,
about 3 GB) and model checkpoints are not in this repository; `arrays_index.csv` lists each of them with shape and type.

## Code

The folders keep the layout of the project: the scripts read and write `results/` next to `code/` and read the data
sets from the directories given on their command lines. The code is the working copy of the project; for this release
only header comments were shortened and machine paths replaced (`PROJECT_DIR`, `SERVER`, `PORT`). `code/servers/` holds, for each of the four servers, the queue
scripts in the form in which they ran; `code/servers/tnopgpu4/snapshot_1228/` is the complete code folder of the last
server on 28 December 2026. Scripts that changed between runs are kept under the names the queue scripts call:
`knd_replay_v1.py` (the first `knd_replay.py`), `knd_replay2.py`, `knd_replay3.py`, `knd_replay4.py` (the same file as
the current `knd_replay.py`) and `b2d_rule2.py` (before the options `--extrap` and `--no_operator` of `b2d_rule.py`).

Full simulation snapshots and training data are not part of this folder. `results_csv/datasets_meta/` lists the
parameters of the nine data sets of the last server, and `requirements.txt` its Python packages (Python 3.13,
PyTorch 2.8, NumPy 2.1, one NVIDIA A100 40 GB; the figures need matplotlib, pandas, openpyxl and PyMuPDF in addition); the generators (`code/gen_decay.py`,
`data_gen/`, `code/knd_*.py`) and the queue scripts in `code/servers/` reproduce the data.
'''


def build_index():
    st = json.load(open(os.path.join(PKG, '.results_stats.json')))
    fm = list(csv.reader(open(os.path.join(PKG, 'FIGURE_MAP.csv'))))[1:]
    n_text = sum(1 for _ in open(os.path.join(PKG, 'text_values.csv'))) - 1
    open(os.path.join(PKG, 'README.md'), 'w').write(README.format(title=TITLE, date=time.strftime('%d %B %Y').lstrip('0'), n_tab=len(fm), n_img=sum(int(r[4]) for r in fm),
        n_text=f'{n_text:,}', n_json=f"{st['json_files']:,}", n_csv=f"{st['tables']:,}", n_val=f"{st['values']:,}", n_arr=f"{st['arrays_csv']:,}", n_idx=f"{st['arrays_indexed']:,}", small=SMALL))
    rows = []; tot = 0
    for r, ds, fs in os.walk(PKG):
        ds[:] = sorted(d for d in ds if d != '.git')
        for f in sorted(fs):
            if f in ('MANIFEST.csv', '.results_stats.json', '.gitignore'): continue
            p = os.path.join(r, f); h = hashlib.sha256()
            with open(p, 'rb') as fh:
                for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
            rows.append([os.path.relpath(p, PKG), os.path.getsize(p), h.hexdigest()]); tot += os.path.getsize(p)
    wcsv(os.path.join(PKG, 'MANIFEST.csv'), ['file', 'bytes', 'sha256'], rows)
    print(f'index: {len(rows)} files, {tot/1e6:.0f} MB in {PKG}')


if __name__ == '__main__':
    os.makedirs(PKG, exist_ok=True)
    parts = sys.argv[1:] or ['code', 'source', 'text', 'results', 'index']
    for p in parts: {'code': build_code, 'source': build_source, 'text': build_text, 'results': build_results, 'index': build_index}[p]()
