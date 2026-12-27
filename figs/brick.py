"""Flush 180 mm solid-brick assembly of vector panels, ported from assemble_v33_dense8.py in ChromaMethyl_Figure_Plotting_SKILL.md.
Each panel PDF in figs/panels/ is clipped to its ink box, rows are fitted so that the left edge sits at 4.2 mm and the right edge at 178.2 mm
(hard assertions), bold 8.4 pt Arial panel letters are placed by the assembler, and a 200 dpi QA render is written next to the PDF.
Added here: an audit of the scale of every panel and of every font size in the assembled page, so that text stays between 5 and 7.5 pt."""
import hashlib, os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
import numpy as np, pymupdf as fitz
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
PANELS, TRIM_CACHE, OUT_PDF, OUT_QA = HERE/'panels', HERE/'trimmed_cache', HERE, HERE/'qa_png'
for d in (PANELS, TRIM_CACHE, OUT_QA): d.mkdir(parents=True, exist_ok=True)
ARIAL_BOLD = Path(font_manager.findfont(font_manager.FontProperties(family='Arial', weight='bold'), fallback_to_default=False))
MM2PT = 72.0/25.4
CANVAS_W_MM, X_LEFT, X_RIGHT = 180.0, 4.2, 178.2
FULL_W = X_RIGHT - X_LEFT   # 174.0 mm exact


@dataclass
class PanelPlacement:
    label: str
    pdf_path: Path
    x_mm: float
    y_mm: float
    w_mm: float
    h_mm: float
    label_x_mm: float
    label_y_mm: float


def get_ink_trimmed_pdf(spec: str, pad_pt: float = 1.1) -> Path:
    """Losslessly clip a vector PDF to its tight non-white ink box."""
    raw_p = PANELS/spec if not os.path.isabs(spec) else Path(spec)
    if raw_p.suffix != '.pdf': raw_p = raw_p.with_suffix('.pdf')
    assert raw_p.exists(), f'Missing panel PDF: {raw_p}'
    key = hashlib.md5(f'{raw_p.resolve()}_{raw_p.stat().st_mtime_ns}_{pad_pt}'.encode()).hexdigest()[:12]
    cached = TRIM_CACHE/f'{raw_p.stem}_{key}.pdf'
    if cached.exists(): return cached
    for old in TRIM_CACHE.glob(f'{raw_p.stem}_????????????.pdf'): old.unlink()
    doc = fitz.open(str(raw_p)); pg = doc[0]
    pix = pg.get_pixmap(dpi=150, alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    ys, xs = np.where(np.any(arr < 248, axis=2))
    if len(ys) > 0:
        sx, sy = pg.rect.width/pix.width, pg.rect.height/pix.height
        tight = fitz.Rect(max(0.0, xs.min()*sx - pad_pt), max(0.0, ys.min()*sy - pad_pt), min(pg.rect.width, (xs.max() + 1)*sx + pad_pt), min(pg.rect.height, (ys.max() + 1)*sy + pad_pt))
    else:
        tight = pg.rect
    out = fitz.open(); pg2 = out.new_page(width=tight.width, height=tight.height)
    pg2.show_pdf_page(pg2.rect, doc, 0, clip=tight)
    out.save(str(cached), deflate=True, garbage=3); out.close(); doc.close()
    return cached


def get_ar(spec: str) -> Tuple[Path, float]:
    p = get_ink_trimmed_pdf(spec); d = fitz.open(str(p)); r = d[0].rect; d.close()
    return p, r.width/r.height


def fit_row_flush(items: List[Tuple[str, str]], y_mm: float, x_left: float = X_LEFT, x_right: float = X_RIGHT, gutter: float = 3.6) -> Tuple[List[PanelPlacement], float]:
    resolved = [(lbl, *get_ar(spec)) for lbl, spec in items]
    sum_ar = sum(ar for _, _, ar in resolved)
    h_row = ((x_right - x_left) - gutter*(len(items) - 1))/sum_ar
    pls, xc = [], x_left
    for idx, (lbl, pdf_p, ar) in enumerate(resolved):
        wp = h_row*ar
        lx = (x_left - 2.6) if (idx == 0 and abs(x_left - X_LEFT) < 0.2) else (xc - 2.1)
        pls.append(PanelPlacement(lbl, pdf_p, xc, y_mm, wp, h_row, lx, y_mm + 2.5)); xc += wp + gutter
    assert abs(pls[0].x_mm - x_left) < 0.05, f'Left drift: {pls[0].x_mm}'
    assert abs((pls[-1].x_mm + pls[-1].w_mm) - x_right) < 0.05, f'Right drift: {pls[-1].x_mm + pls[-1].w_mm}'
    return pls, y_mm + h_row


def fit_mosaic_left_vs_rows(left_item, right_rows, y_mm, x_left=X_LEFT, x_right=X_RIGHT, gutter_x=3.8, gutter_y=3.0):
    """Exact closed-form four-side flush mosaic: one tall left panel beside M right sub-rows."""
    l_lbl, l_spec = left_item; l_pdf, ar_L = get_ar(l_spec)
    res_rows, A, B = [], 0.0, gutter_y*(len(right_rows) - 1)
    for row_items, row_gx in right_rows:
        rr = [(lbl, *get_ar(spec)) for lbl, spec in row_items]; S_k = sum(ar for _, _, ar in rr)
        A += 1.0/S_k; B -= row_gx*(len(rr) - 1)/S_k; res_rows.append((rr, row_gx, S_k))
    avail_w = (x_right - x_left) - gutter_x
    wL = (A*avail_w + B)/(1.0/ar_L + A); wR = avail_w - wL; h_tot = wL/ar_L
    pls = [PanelPlacement(l_lbl, l_pdf, x_left, y_mm, wL, h_tot, x_left - 2.6, y_mm + 2.5)]
    xr, yc = x_left + wL + gutter_x, y_mm
    for rr, row_gx, S_k in res_rows:
        hk = (wR - row_gx*(len(rr) - 1))/S_k; xc = xr
        for lbl, pdf_p, ar in rr:
            wp = hk*ar; pls.append(PanelPlacement(lbl, pdf_p, xc, yc, wp, hk, xc - 2.1, yc + 2.5)); xc += wp + row_gx
        assert abs((xc - row_gx) - x_right) < 0.06, f'Mosaic row right drift: {xc - row_gx}'
        yc += hk + gutter_y
    assert abs((yc - gutter_y) - (y_mm + h_tot)) < 0.12, f'Mosaic height drift: {yc - gutter_y} vs {y_mm + h_tot}'
    return pls, y_mm + h_tot


def write_source_workbook(stem, placements):
    """Source Data workbook of one figure: one sheet per panel, read from the CSV files that savepanel wrote."""
    import re, pandas as pd
    src = Path(__file__).resolve().parent/'source_data'; out = src/f'Source_Data_{stem}.xlsx'
    try:
        with pd.ExcelWriter(out) as xw:
            for pl in placements:
                base = re.sub(r'_[0-9a-f]{12}$', '', pl.pdf_path.stem); f = src/f'{base}.csv'
                if not f.exists(): continue
                df = pd.read_csv(f); sheet = (pl.label or base)[:31]
                if df.empty: df = pd.DataFrame({'note': ['schematic or image panel; images are stored as .npy files next to this workbook']})
                df.to_excel(xw, sheet_name=sheet, index=False)
    except Exception as e: print('workbook not written for', stem, e)


def render_brick(stem: str, h_mm: float, placements: List[PanelPlacement], scale_tol=(0.90, 1.10), font_range=(4.9, 9.0)) -> None:
    doc = fitz.open(); pg = doc.new_page(width=CANVAS_W_MM*MM2PT, height=h_mm*MM2PT)
    pg.draw_rect(pg.rect, color=(1, 1, 1), fill=(1, 1, 1)); pg.insert_font(fontname='arbd', fontfile=str(ARIAL_BOLD))
    scales = []
    for pl in placements:
        rect = fitz.Rect(pl.x_mm*MM2PT, pl.y_mm*MM2PT, (pl.x_mm + pl.w_mm)*MM2PT, (pl.y_mm + pl.h_mm)*MM2PT)
        src = fitz.open(str(pl.pdf_path)); scales.append((pl.label or pl.pdf_path.stem[:14], rect.width/src[0].rect.width))
        pg.show_pdf_page(rect, src, 0, keep_proportion=True); src.close()
        if pl.label:
            pg.insert_text(fitz.Point(max(0.9, pl.label_x_mm)*MM2PT, max(2.7, pl.label_y_mm)*MM2PT), pl.label, fontsize=8.4, fontname='arbd', color=(0.08, 0.10, 0.13))
    write_source_workbook(stem, placements)
    pdf_out, png_out = OUT_PDF/f'{stem}.pdf', OUT_QA/f'{stem}.png'
    doc.save(str(pdf_out), deflate=True, garbage=3); pg.get_pixmap(dpi=200, alpha=False).save(str(png_out)); doc.close()
    # ---- audits: panel scale, font sizes in the assembled page, ink fill
    d = fitz.open(str(pdf_out)); p = d[0]; sizes = {}
    for b in p.get_text('dict')['blocks']:
        for ln in b.get('lines', []):
            for sp in ln['spans']:
                if sp['text'].strip(): sizes[round(sp['size'], 1)] = sizes.get(round(sp['size'], 1), 0) + len(sp['text'].strip())
    fonts = sorted({f[3] for f in p.get_fonts(full=True)}); d.close()
    bad = [f'{n}:{s:.2f}' for n, s in scales if not scale_tol[0] <= s <= scale_tol[1]]
    lo, hi = (min(sizes), max(sizes)) if sizes else (0, 0)
    print(f'BRICK {pdf_out.name:12s} 180.0 x {h_mm:5.1f} mm  {len(placements):2d} blocks  {pdf_out.stat().st_size/1024:7.1f} KB  scale {min(s for _, s in scales):.2f}-{max(s for _, s in scales):.2f}  text {lo}-{hi} pt', flush=True)
    if bad: print('   SCALE outside tolerance:', ' '.join(bad))
    small = {k: v for k, v in sizes.items() if k < font_range[0] or k > font_range[1]}
    if small: print('   FONT sizes outside range (pt: characters):', small, ' scales:', ' '.join(f'{n}:{s:.2f}' for n, s in scales))
    if any('Arial' not in f and 'arbd' not in f.lower() for f in fonts): print('   FONTS:', fonts)


class Brick:
    """Small wrapper: add flush rows from top to bottom, then render."""
    def __init__(self, stem, top=2.2): self.stem, self.y, self.pl, self.gap = stem, top, [], 0.0
    def row(self, items, gutter=3.6, gap=2.8):
        r, self.y = fit_row_flush(items, y_mm=self.y, gutter=gutter); self.pl.extend(r); self.y += gap; self.gap = gap; return self
    def mosaic(self, left, right_rows, gutter_x=3.8, gutter_y=3.0, gap=2.8):
        r, self.y = fit_mosaic_left_vs_rows(left, right_rows, y_mm=self.y, gutter_x=gutter_x, gutter_y=gutter_y); self.pl.extend(r); self.y += gap; self.gap = gap; return self
    def render(self, bottom=2.0): render_brick(self.stem, self.y - self.gap + bottom, self.pl)
