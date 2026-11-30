"""File > Export Report: a processing report in the manner of a photogrammetry report
(inputs, then parameters, then results), written as a PDF by Qt with no extra packages.

collect(app) gathers everything from the running app into a plain dict (no Qt widgets),
and write_pdf(data, path) lays it out. The discussion is written from the numbers by fixed
rules, offline; nothing is sent anywhere.
"""
import datetime
import html
import math
import os
import platform
import sys

import numpy as np
from PySide6.QtCore import QMarginsF, QPointF, QRectF, QSizeF, Qt, QUrl
from PySide6.QtGui import (QColor, QFont, QImage, QPageLayout, QPageSize, QPainter, QPdfWriter,
                           QPen, QTextDocument)

import app_info as A

# Chart inks (validated categorical slots 1 and 2 of the dataviz reference palette).
BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e3e3e3"
MAP_MAX_PX = 1800
CHART_W = 1100   # chart units; text at 24 units prints near 9.5 pt at the report width
MAX_FIG_H_PT = 400
PX = 96 / 72          # layout units per point


# ----------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------
def _pct(v, nd=1):
    return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100 * v:.{nd}f}%"


def _num(v, nd=0):
    if v is None:
        return "–"
    return f"{v:,.{nd}f}"


def _esc(s):
    return html.escape(str(s))


def _get(d, *keys):
    for k in keys:
        if isinstance(d, dict) and d.get(k) is not None:
            return d[k]
    return None


def _crs_name(crs):
    if crs is None:
        return "–"
    try:
        name = crs.to_wkt().split('"')[1]
    except Exception:
        name = str(crs)
    try:
        epsg = crs.to_epsg()
        return f"{name} (EPSG:{epsg})" if epsg else name
    except Exception:
        return name


def _fmt_bytes(n):
    if not n:
        return "–"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:,.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024.0


def _stride(h, w, max_px=MAP_MAX_PX):
    return max(1, int(math.ceil(max(h, w) / max_px)))


# ----------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------
def _scale_bar(img, metres_per_px):
    """ Draws a scale bar (1-2-5 steps) in the lower right corner of img. """
    if not metres_per_px or metres_per_px <= 0:
        return
    target = img.width() * 0.2 * metres_per_px
    exp = 10 ** math.floor(math.log10(target))
    step = max((s * exp for s in (1, 2, 5, 10) if s * exp <= target), default=exp)
    bar_px = step / metres_per_px
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    f = QFont("Arial")
    f.setPixelSize(max(12, img.width() // 60))
    p.setFont(f)
    label = f"{step:g} m" if step < 1000 else f"{step / 1000:g} km"
    x1 = img.width() - 24 - bar_px
    y = img.height() - 24
    p.fillRect(QRectF(x1 - 10, y - f.pixelSize() - 14, bar_px + 20, f.pixelSize() + 24), QColor(255, 255, 255, 220))
    pen = QPen(QColor(INK), max(2, img.width() // 600))
    p.setPen(pen)
    p.drawLine(QPointF(x1, y), QPointF(x1 + bar_px, y))
    p.drawLine(QPointF(x1, y - 6), QPointF(x1, y))
    p.drawLine(QPointF(x1 + bar_px, y - 6), QPointF(x1 + bar_px, y))
    p.drawText(QRectF(x1, y - f.pixelSize() - 10, bar_px, f.pixelSize() + 4), Qt.AlignCenter, label)
    p.end()


def ortho_image(ortho_data, valid_mask, metres_per_px):
    """ The orthomosaic (3, h, w uint8) as a QImage, white outside the valid area. """
    if ortho_data is None:
        return None
    _, h, w = ortho_data.shape
    s = _stride(h, w)
    rgb = np.ascontiguousarray(np.transpose(ortho_data[:, ::s, ::s], (1, 2, 0)))
    if valid_mask is not None:
        rgb = rgb.copy()
        rgb[~valid_mask[::s, ::s]] = 255
    img = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()
    _scale_bar(img, metres_per_px * s)
    return img


def class_map_image(class_raster, colors, metres_per_px):
    """ A classified raster (values 1..n, 0 = none) as a QImage in the class colors. """
    if class_raster is None:
        return None
    h, w = class_raster.shape
    s = _stride(h, w)
    small = class_raster[::s, ::s]
    lut = np.full((256, 3), 255, np.uint8)
    for i, c in enumerate(colors, start=1):
        q = QColor(c)
        lut[i] = (q.red(), q.green(), q.blue())
    rgb = np.ascontiguousarray(lut[small])
    img = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()
    _scale_bar(img, metres_per_px * s)
    return img


def _chart_canvas(w, h):
    """ Charts are drawn in w x h units onto an image twice that size, for sharp print. """
    img = QImage(2 * w, 2 * h, QImage.Format_RGB32)
    img.fill(QColor("white"))
    p = QPainter(img)
    p.scale(2, 2)
    p.setRenderHint(QPainter.Antialiasing)
    p.setRenderHint(QPainter.TextAntialiasing)
    return img, p


def _font(px, bold=False):
    f = QFont("Arial")
    f.setPixelSize(px)
    f.setBold(bold)
    return f


def progression_chart(iters):
    """ Overall accuracy by iteration: a 2 px line with 9 px markers; the area-weighted
    estimate with its 95% CI as a whisker where the sample is stratified. A hollow marker
    is an iteration scored on a sample that was not independent. """
    pts = [it for it in iters if it.get("oa") is not None]
    if not pts:
        return None
    W, H = CHART_W, 640
    img, p = _chart_canvas(W, H)
    L, R, T, B = 120, 60, 40, 110
    pw, ph = W - L - R, H - T - B

    def val(it):
        return it["oa_strat"] if it.get("oa_strat") is not None else it["oa"]

    lows = [val(it) - (it.get("oa_ci") or 0) for it in pts]
    highs = [val(it) + (it.get("oa_ci") or 0) for it in pts]
    lo = max(0.0, math.floor(min(lows) * 10 - 0.5) / 10)
    hi = min(1.0, math.ceil(max(highs) * 10 + 0.5) / 10)
    if hi - lo < 0.2:
        lo = max(0.0, hi - 0.2)
    ys = lambda v: T + ph * (1 - (v - lo) / (hi - lo))
    n = len(pts)
    xs = lambda i: L + (pw * (i + 0.5) / n)

    p.setFont(_font(24))
    step = 0.05 if hi - lo <= 0.4 else 0.1
    v = lo
    while v <= hi + 1e-9:
        y = ys(v)
        p.setPen(QPen(QColor(GRID), 2))
        p.drawLine(QPointF(L, y), QPointF(W - R, y))
        p.setPen(QColor(INK_2))
        p.drawText(QRectF(0, y - 16, L - 16, 32), Qt.AlignRight | Qt.AlignVCenter, f"{v * 100:.0f}%")
        v += step
    for i, it in enumerate(pts):
        p.setPen(QColor(INK_2))
        p.drawText(QRectF(xs(i) - 80, T + ph + 14, 160, 32), Qt.AlignHCenter | Qt.AlignTop, f"#{it['n']}")
    p.drawText(QRectF(L, H - 44, pw, 34), Qt.AlignHCenter, "Iteration")

    # whiskers
    for i, it in enumerate(pts):
        if it.get("oa_ci"):
            c = QColor(BLUE)
            c.setAlpha(150)
            p.setPen(QPen(c, 3))
            x, y1, y2 = xs(i), ys(val(it) - it["oa_ci"]), ys(val(it) + it["oa_ci"])
            p.drawLine(QPointF(x, y1), QPointF(x, y2))
            p.drawLine(QPointF(x - 10, y1), QPointF(x + 10, y1))
            p.drawLine(QPointF(x - 10, y2), QPointF(x + 10, y2))
    # line
    p.setPen(QPen(QColor(BLUE), 4))
    for i in range(1, n):
        p.drawLine(QPointF(xs(i - 1), ys(val(pts[i - 1]))), QPointF(xs(i), ys(val(pts[i]))))
    # markers (white ring keeps them apart from the line)
    for i, it in enumerate(pts):
        x, y = xs(i), ys(val(it))
        p.setPen(QPen(QColor("white"), 4))
        p.setBrush(QColor("white"))
        p.drawEllipse(QPointF(x, y), 13, 13)
        p.setPen(QPen(QColor(BLUE), 4))
        p.setBrush(QColor("white") if it.get("independent") is False else QColor(BLUE))
        p.drawEllipse(QPointF(x, y), 9, 9)
    # direct label on the last point only
    last = pts[-1]
    p.setPen(QColor(INK))
    p.setFont(_font(26, True))
    txt = f"{val(last) * 100:.1f}%"
    x, y = xs(n - 1), ys(val(last) + (last.get("oa_ci") or 0))   # above the whisker, if any
    p.drawText(QRectF(x - 140, max(0, y - 46), 280, 34), Qt.AlignCenter, txt)
    p.end()
    return img


def ua_pa_chart(classes, ua, pa):
    """ User's and producer's accuracy per class as paired horizontal bars, 0-100%. """
    rows = [c for c in classes if (ua.get(c) is not None or pa.get(c) is not None)]
    if not rows:
        return None
    bar, gap, group_gap = 22, 4, 26
    W = CHART_W
    L, R, T = 300, 140, 70
    H = T + len(rows) * (2 * bar + gap + group_gap) + 60
    img, p = _chart_canvas(W, H)
    pw = W - L - R
    p.setFont(_font(24))
    # legend
    for k, (name, col) in enumerate((("User's accuracy", BLUE), ("Producer's accuracy", ORANGE))):
        x = L + k * 340
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(col))
        p.drawRoundedRect(QRectF(x, 16, 26, 26), 4, 4)
        p.setPen(QColor(INK))
        p.drawText(QRectF(x + 36, 10, 300, 38), Qt.AlignVCenter, name)
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        x = L + pw * v
        p.setPen(QPen(QColor(GRID), 2))
        p.drawLine(QPointF(x, T - 8), QPointF(x, H - 50))
        p.setPen(QColor(INK_2))
        p.drawText(QRectF(x - 60, H - 46, 120, 32), Qt.AlignHCenter, f"{int(v * 100)}%")
    y = T
    for c in rows:
        p.setPen(QColor(INK))
        p.drawText(QRectF(0, y, L - 20, 2 * bar + gap), Qt.AlignRight | Qt.AlignVCenter, c)
        for v, col, yy in ((ua.get(c), BLUE, y), (pa.get(c), ORANGE, y + bar + gap)):
            if v is None or (isinstance(v, float) and math.isnan(v)):
                p.setPen(QColor(INK_2))
                p.drawText(QRectF(L + 6, yy, 200, bar), Qt.AlignVCenter, "no points")
                continue
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(col))
            p.drawRoundedRect(QRectF(L, yy, max(2.0, pw * v), bar), 4, 4)
            p.setPen(QColor(INK))
            p.drawText(QRectF(L + pw * v + 8, yy - 4, 120, bar + 8), Qt.AlignVCenter, f"{v * 100:.0f}%")
        y += 2 * bar + gap + group_gap
    p.end()
    return img


def area_chart(rows):
    """ Mapped area per class (ha), horizontal bars in each class's own color. """
    rows = [r for r in rows if r.get("area_ha")]
    if not rows:
        return None
    rows = sorted(rows, key=lambda r: -r["area_ha"])
    bar, gap = 34, 16
    W = CHART_W
    L, R, T = 300, 260, 20
    H = T + len(rows) * (bar + gap) + 20
    img, p = _chart_canvas(W, H)
    pw = W - L - R
    top = max(r["area_ha"] for r in rows)
    p.setFont(_font(24))
    y = T
    for r in rows:
        p.setPen(QColor(INK))
        p.drawText(QRectF(0, y, L - 20, bar), Qt.AlignRight | Qt.AlignVCenter, r["name"])
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(r["color"]))
        wbar = max(2.0, pw * r["area_ha"] / top)
        p.drawRoundedRect(QRectF(L, y, wbar, bar), 4, 4)
        p.setPen(QColor(INK))
        p.drawText(QRectF(L + wbar + 10, y, 260, bar), Qt.AlignVCenter,
                   f"{r['area_ha']:,.2f} ha  ({_pct(r.get('share'))})")
        y += bar + gap
    p.end()
    return img


# ----------------------------------------------------------------------------------
# Collecting the facts from the app
# ----------------------------------------------------------------------------------
# ----------------------------------------------------------------------------------
# Feature gallery: what the Random Forest sees, per segment, on one window of the map
# ----------------------------------------------------------------------------------
# Sequential ramp (one hue, light = low, dark = high), blue slot of the chart palette.
RAMP = [(0.0, "#f1f6fd"), (0.35, "#9cc4f2"), (0.7, "#257de0"), (1.0, "#0c2c55")]
GALLERY_HANDCRAFTED = [
    ("exg_mean", "Greenness (ExG)", "color: how green the segment is"),
    ("brightness_mean", "Brightness", "color: mean intensity, picks out shadow"),
    ("entropy", "Texture entropy", "texture: how varied the pixels are"),
    ("homogeneity", "Texture homogeneity", "texture: how smooth the surface is"),
    ("circularity", "Circularity", "shape: compact vs elongated"),
    ("dsm_rel_neighbors", "Height vs neighbors", "height: above or below adjacent segments"),
]
GALLERY_TILE_PX = 640
GALLERY_SEGMENTS = 260          # about this many segments in the window


def _ramp_lut():
    stops = [(t, QColor(c)) for t, c in RAMP]
    lut = np.zeros((256, 3), np.uint8)
    for i in range(256):
        t = i / 255
        for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
            if t <= t1:
                f = (t - t0) / (t1 - t0)
                lut[i] = [round(a + (b - a) * f) for a, b in
                          ((c0.red(), c1.red()), (c0.green(), c1.green()), (c0.blue(), c1.blue()))]
                break
    return lut


def _gallery_window(seg, valid, n_seg):
    """ A square window near the middle of the valid area holding about GALLERY_SEGMENTS
    segments, and the stride that brings it down to GALLERY_TILE_PX. """
    h, w = seg.shape
    valid_px = int(valid.sum()) if valid is not None else h * w
    side = int(math.sqrt(GALLERY_SEGMENTS * valid_px / max(1, n_seg)))
    side = max(32, min(side, h, w))
    if valid is not None and valid.any():
        rows, cols = np.nonzero(valid[::max(1, h // 400), ::max(1, w // 400)])
        cy, cx = int(np.median(rows) * max(1, h // 400)), int(np.median(cols) * max(1, w // 400))
    else:
        cy, cx = h // 2, w // 2
    r0 = min(max(0, cy - side // 2), h - side)
    c0 = min(max(0, cx - side // 2), w - side)
    stride = max(1, int(math.ceil(side / GALLERY_TILE_PX)))
    return (slice(r0, r0 + side, stride), slice(c0, c0 + side, stride)), side


def _qimage_rgb(rgb):
    rgb = np.ascontiguousarray(rgb)
    return QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()


def _value_tile(seg_win, lut_values, mask):
    """ Each segment filled with its value, 2-98 % stretched over the segments shown. """
    ids = np.unique(seg_win[mask])
    vals = lut_values[ids]
    vals = vals[np.isfinite(vals)]
    if len(vals) < 2:
        return None
    lo, hi = np.percentile(vals, (2, 98))
    if hi - lo <= 1e-12:
        return None
    v = lut_values[seg_win]
    idx = np.clip((v - lo) / (hi - lo) * 255, 0, 255)
    idx = np.where(np.isfinite(idx), idx, 0).astype(np.uint8)
    rgb = _ramp_lut()[idx]
    rgb[~mask] = 255
    return _qimage_rgb(rgb)


def _pca3(X, max_fit=20000):
    """ First three principal components of X (n x d), fitted on up to max_fit rows. """
    X = X.astype(np.float32)
    mu = X.mean(axis=0)
    fit = X if len(X) <= max_fit else X[np.random.default_rng(0).choice(len(X), max_fit, replace=False)]
    _, _, vt = np.linalg.svd(fit - mu, full_matrices=False)
    return (X - mu) @ vt[:3].T


def feature_gallery(engine, deep, backbone_name):
    """ Tiles for the report: the image, the segments, a few hand-crafted features and the
    deep appearance features (PC1-3 as red, green, blue) on one window of the map.
    Returns (tiles, window_m) where tiles = [{img, title, desc, kind}]. """
    seg = getattr(engine, "segmented_image", None)
    fdf = getattr(engine, "features_df", None)
    if seg is None or fdf is None or len(fdf) == 0 or engine.ortho_data is None:
        return [], None
    valid = engine.valid_mask
    win, side = _gallery_window(seg, valid, len(fdf))
    seg_win = seg[win]
    mask = (seg_win > 0) if valid is None else (valid[win] & (seg_win > 0))
    n = int(seg.max()) + 1
    tiles = []

    rgb = np.transpose(engine.ortho_data[:, win[0], win[1]], (1, 2, 0)).copy()
    if rgb.dtype != np.uint8:
        rgb = (rgb / max(1, rgb.max()) * 255).astype(np.uint8)
    rgb[~mask] = 255
    tiles.append({"img": _qimage_rgb(rgb), "title": "Orthomosaic", "desc": "the window shown in every tile",
                  "kind": "image"})
    edge = np.zeros(seg_win.shape, bool)
    edge[:, 1:] |= seg_win[:, 1:] != seg_win[:, :-1]
    edge[1:, :] |= seg_win[1:, :] != seg_win[:-1, :]
    seg_rgb = rgb.copy()
    seg_rgb[edge] = (255, 214, 0)
    tiles.append({"img": _qimage_rgb(seg_rgb), "title": "Segments",
                  "desc": f"{len(np.unique(seg_win[mask])):,} SLIC segments; each is one sample", "kind": "image"})

    for col, title, desc in GALLERY_HANDCRAFTED:
        if col not in fdf.columns:
            continue
        lut = np.full(n, np.nan, np.float64)
        ids = fdf.index.values.astype(np.int64)
        ok = (ids >= 0) & (ids < n)
        lut[ids[ok]] = fdf[col].values[ok].astype(np.float64)
        img = _value_tile(seg_win, lut, mask)
        if img is not None:
            tiles.append({"img": img, "title": title, "desc": desc, "kind": "handcrafted"})

    if deep and deep.get("feats"):
        ids = np.asarray(deep["ids"]).astype(np.int64)
        ok = (ids >= 0) & (ids < n)
        for k in sorted(deep["feats"]):
            try:
                Z = _pca3(np.asarray(deep["feats"][k]))
            except Exception:
                continue
            rgb_d = np.zeros(seg_win.shape + (3,), np.uint8)
            shown = np.unique(seg_win[mask])
            for j in range(3):
                lut = np.full(n, np.nan)
                lut[ids[ok]] = Z[ok, j]
                v = lut[shown]
                v = v[np.isfinite(v)]
                if len(v) < 2:
                    continue
                lo, hi = np.percentile(v, (2, 98))
                ch = np.clip((lut[seg_win] - lo) / max(hi - lo, 1e-9) * 255, 0, 255)
                rgb_d[..., j] = np.where(np.isfinite(ch), ch, 0).astype(np.uint8)
            rgb_d[~mask] = 255
            size = f"{float(k):g} m" if not isinstance(k, str) else k
            tiles.append({"img": _qimage_rgb(rgb_d), "title": f"{backbone_name}, {size} patch",
                          "desc": f"{np.asarray(deep['feats'][k]).shape[1]} numbers per segment; PC1-3 as red, "
                                  "green, blue. Similar color = similar appearance", "kind": "deep"})
    m_per_px = None
    tr = (engine.ortho_meta or {}).get("transform")
    if tr is not None:
        m_per_px = abs(tr.a) * (111320.0 if getattr(engine, "native_crs_is_geographic", False) else 1.0)
    return tiles, (side * m_per_px if m_per_px else None)



def _system_info():
    info = {"Operating system": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "Python": platform.python_version()}
    cpu = platform.processor() or platform.machine()
    info["CPU"] = cpu
    try:
        import psutil
        info["RAM"] = f"{psutil.virtual_memory().total / 1024 ** 3:.1f} GB"
        info["CPU cores"] = f"{psutil.cpu_count(logical=False)} physical, {psutil.cpu_count()} logical"
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            info["GPU"] = torch.cuda.get_device_name(0)
        else:
            info["GPU"] = "none used (CPU)"
    except Exception:
        info["GPU"] = "none used (CPU)"
    versions = {}
    for mod in ("numpy", "scipy", "sklearn", "skimage", "rasterio", "geopandas", "PySide6", "torch"):
        m = sys.modules.get(mod)
        if m is not None and getattr(m, "__version__", None):
            versions[mod] = m.__version__
    return info, versions


def _fieldlabel_summary(app):
    out = []
    reg = getattr(app, "fieldlabel_registry", None)
    if reg is None or not getattr(app, "workspace_dir", None):
        return out
    try:
        reg.set_workspace(app.workspace_dir)
        for sid in reg.ids():
            st = reg.get(sid)
            m = st.meta()
            stats = st.helper_stats()
            res = st.results()
            agree = sum((s["agreement"] or 0) * s["compared"] for s in stats)
            comp = sum(s["compared"] for s in stats)
            out.append({"name": m.get("name"), "points": len(res),
                        "tagged": sum(1 for r in res if r["status"] != "untagged"),
                        "agreed": sum(1 for r in res if r["status"] == "labeled"),
                        "review": sum(1 for r in res if r["status"] in ("disagree", "unsure", "none")),
                        "helpers": len(stats), "active_helpers": sum(1 for s in stats if s["tagged"]),
                        "agreement": (agree / comp) if comp else None,
                        "median_s": float(np.median([s["median_s"] for s in stats if s["median_s"] is not None]))
                        if any(s["median_s"] is not None for s in stats) else None,
                        "patch_m": m.get("patch_m"), "status": m.get("status"),
                        "used_note": m.get("used_note"), "sample_id": m.get("sample_id")})
    except Exception as e:
        print(f"Report: could not read the Field Labeling sets ({e}).")
    return out


def _samples_summary(app):
    """ One row per validation sample. Uses the app's own summary when it has one, else
    groups the accuracy points by sample_id (or treats them as one sample). """
    for name in ("validation_samples", "accuracy_samples_summary"):
        fn = getattr(app, name, None)
        if callable(fn):
            try:
                return list(fn())
            except Exception:
                pass
    gdf = getattr(app.engine, "accuracy_points_gdf", None)
    if gdf is None or len(gdf) == 0:
        return []
    groups = gdf.groupby("sample_id") if "sample_id" in gdf.columns else [(1, gdf)]
    rows = []
    for sid, g in groups:
        strat = "stratum" in g.columns and g["stratum"].notna().any()
        rows.append({"id": sid, "name": f"Sample {sid}", "design": "stratified" if strat else "random",
                     "n_points": len(g), "n_labelled": int(g["reference_class"].notna().sum()),
                     "sources": g["source"].value_counts().to_dict() if "source" in g.columns else {}})
    return rows


def _matrix_from_points(points, classes):
    """ Error matrix (rows: map, columns: reference) from a scored set's points. """
    try:
        if points is None or len(points) == 0 or "predicted_class" not in points.columns:
            return None
        import pandas as pd
        ok = points["reference_class"].isin(classes) & points["predicted_class"].isin(classes)
        if not ok.any():
            return None
        m = pd.crosstab(points.loc[ok, "predicted_class"], points.loc[ok, "reference_class"])
        return m.reindex(index=classes, columns=classes, fill_value=0)
    except Exception:
        return None


def collect(app):
    """ Everything the report shows, read from the running app. Missing parts are left out. """
    e = app.engine
    meta = e.ortho_meta or {}
    tr = meta.get("transform")
    px = abs(tr.a) if tr is not None else (e.effective_pixel_size or 0)
    geographic = bool(getattr(e, "native_crs_is_geographic", False))
    m_per_px = px * 111320.0 if geographic else px
    valid = e.valid_mask
    valid_px = int(valid.sum()) if valid is not None else None
    area_ha = valid_px * m_per_px ** 2 / 1e4 if valid_px is not None else None

    data = {"title": "Classification Report", "date": datetime.date.today().strftime("%d %B %Y"),
            "generated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
            "version": f"{A.APP_NAME} {A.APP_VERSION}", "workspace": app.workspace_dir}

    ortho_path = e.ortho_path
    data["input"] = {
        "Orthomosaic": os.path.basename(ortho_path) if ortho_path else "–",
        "File size": _fmt_bytes(os.path.getsize(ortho_path)) if ortho_path and os.path.exists(ortho_path) else "–",
        "Size (source)": (f"{e.file_width:,} × {e.file_height:,} px" if e.file_width else "–"),
        "Resolution (source)": (f"{e.native_pixel_size * (111320 if geographic else 1) * 100:.2f} cm/px"
                                if e.native_pixel_size else "–"),
        "Working resolution": f"{m_per_px * 100:.2f} cm/px" if m_per_px else "–",
        "Working size": f"{meta.get('width', 0):,} × {meta.get('height', 0):,} px" if meta else "–",
        "Coordinate system": _crs_name(meta.get("crs")),
        "Bands": f"{e.source_bands} ({e.source_dtype}), RGB used" if e.source_bands else "–",
        "Mapped area": f"{area_ha:,.2f} ha" if area_ha else "–",
    }
    if e.extent is not None:
        c, r, w, h = e.extent
        data["input"]["Processed extent"] = f"{w:,} × {h:,} px from column {c:,}, row {r:,} (Process This Extent Only)"
    if e.dsm_path:
        data["input"]["DSM"] = os.path.basename(e.dsm_path)

    n_seg = len(e.features_df) if e.features_df is not None else None
    data["segmentation"] = {
        "Method": "SLIC superpixels",
        "Target segments": _num(app.n_segments_spinbox.value()) if hasattr(app, "n_segments_spinbox") else "–",
        "Compactness": f"{app.compactness_dspinbox.value():g}" if hasattr(app, "compactness_dspinbox") else "–",
        "Smoothing (sigma)": f"{app.sigma_dspinbox.value():g}" if hasattr(app, "sigma_dspinbox") else "–",
        "Segments": _num(n_seg),
        "Mean segment size": (f"{valid_px * m_per_px ** 2 / n_seg:,.2f} m²" if n_seg and valid_px else "–"),
        "Feature resolution": (f"{e.feature_pixel_size * (111320 if geographic else 1) * 100:.2f} cm/px"
                               if getattr(e, "feature_pixel_size", None) else "–"),
    }

    feats = list(e.features_df.columns) if e.features_df is not None else []
    use_deep = bool(getattr(app, "use_deep_check", None) and app.use_deep_check.isChecked())
    deep = getattr(app, "deep", None)
    deep = deep if isinstance(deep, dict) else None
    backbone = None
    if deep is not None:
        try:
            import obia_discover as od
            backbone = od.backbone_short(deep.get("backbone"))
        except Exception:
            backbone = str(deep.get("backbone") or "DINOv2")
    used = list(getattr(app, "classifier_features", None) or [])
    hand = [f for f in (used or feats) if not str(f).startswith("deep_")]
    n_deep = (len([f for f in used if str(f).startswith("deep_")]) if used
              else (len(deep["feats"]) * 10 if (deep and use_deep) else 0))
    data["features"] = {"count": len(hand) if (used or feats) else 0, "deep": use_deep and n_deep > 0, "backbone": backbone,
                        "names": used or feats, "n_deep": n_deep, "deep_computed": deep is not None,
                        "deep_dims": ({f"{float(k):g} m": int(np.asarray(v).shape[1]) for k, v in deep["feats"].items()}
                                      if deep else {})}
    try:
        data["gallery"], data["gallery_m"] = feature_gallery(e, deep, backbone or "DINOv2")
    except Exception as ex:
        print(f"Report: feature gallery skipped ({ex}).")
        data["gallery"], data["gallery_m"] = [], None

    # classes, training samples and mapped areas
    classes = list(app.classes.keys())
    colors = [app.classes[c]["color"].name() for c in classes]
    raster = getattr(app, "sieved_classified_raster_ints", None)
    counts = np.bincount(raster.ravel(), minlength=len(classes) + 1) if raster is not None else None
    total_mapped = counts[1:].sum() if counts is not None else 0
    rows = []
    for i, c in enumerate(classes, start=1):
        a = counts[i] * m_per_px ** 2 / 1e4 if counts is not None and i < len(counts) else None
        rows.append({"name": c, "color": app.classes[c]["color"].name(),
                     "samples": len(app.classes[c]["training_segments"]),
                     "area_ha": a, "share": (counts[i] / total_mapped) if counts is not None and total_mapped else None})
    data["classes"] = rows

    refine = app._refine_settings() if hasattr(app, "_refine_settings") else {}
    sieve_px = app.gen_spinbox.value() if hasattr(app, "gen_spinbox") else 0
    data["classification"] = {
        "Classifier": "Random Forest, 100 trees (scikit-learn)",
        "Classifier features": (f"{data['features']['count']} color, texture, shape"
                                + (" and height" if e.dsm_path else "") + " features"
                                + (f" + deep appearance features ({backbone or 'DINOv2'})" if use_deep else "")),
        "Training samples": f"{sum(r['samples'] for r in rows):,} segments in {len(rows)} classes",
        "Greenness refinement": ("off" if not refine.get("enabled") else
                                 f"{refine.get('green')} / {refine.get('other')}, ExG cutoff {refine.get('cutoff')}, "
                                 f"{refine.get('mode')} mode"),
        "Minimum mapping unit": ("none" if not sieve_px else
                                 f"{sieve_px:,} px ({sieve_px * m_per_px ** 2:,.1f} m²)"),
    }

    # images
    data["ortho_img"] = ortho_image(e.ortho_data, valid, m_per_px)
    data["map_img"] = class_map_image(raster, colors, m_per_px) if raster is not None else None

    # accuracy
    iters = []
    for it in getattr(app, "iterations", []) or []:
        if it.get("oa") is None:
            continue
        ua = _get(it, "users_accuracy", "ua") or {}
        pa = _get(it, "producers_accuracy", "pa") or {}
        n_train = sum(len(c[2]) for c in it.get("classes") or [])
        iters.append({"n": it["n"], "time": it.get("time"), "oa": it["oa"], "oa_strat": it.get("oa_strat"),
                      "oa_ci": it.get("oa_ci"), "n_labeled": it.get("n_labeled"),
                      "sample": it.get("sample_name") or "–", "design": it.get("sample_design"),
                      "independent": it.get("independent", True), "train": n_train,
                      "ua": {k: (None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v))
                             for k, v in dict(ua).items()},
                      "pa": {k: (None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v))
                             for k, v in dict(pa).items()},
                      "image": it.get("image"), "matrix": it.get("matrix") if it.get("matrix") is not None
                      else _matrix_from_points(it.get("points"), classes)})
    data["iterations"] = iters
    data["samples"] = _samples_summary(app)
    data["fieldlabel"] = _fieldlabel_summary(app)
    data["system"], data["versions"] = _system_info()
    data["discussion"] = discussion(data)
    return data


# ----------------------------------------------------------------------------------
# The written discussion
# ----------------------------------------------------------------------------------
def discussion(data):
    """ A few paragraphs written from the numbers by fixed rules. """
    iters = data.get("iterations") or []
    out = []
    if not iters:
        return ["No accuracy assessment has been run yet, so the map's accuracy is not known. "
                "Draw a validation sample on the Accuracy tab, label it and run the assessment before "
                "reporting this map."]
    last = iters[-1]
    best = last["oa_strat"] if last.get("oa_strat") is not None else last["oa"]
    s = (f"The final map was assessed in iteration {last['n']} against "
         f"{_esc(last['sample']) if last['sample'] != '–' else 'its validation sample'}"
         f"{' (' + last['design'] + ' design)' if last.get('design') and last['design'] not in str(last['sample']) else ''}"
         f", using "
         f"{_num(last.get('n_labeled'))} labeled reference points. Its overall accuracy is {_pct(last['oa'])}")
    if last.get("oa_strat") is not None:
        s += (f"; weighted by the mapped area of each class it is {_pct(last['oa_strat'])} "
              f"± {_pct(last.get('oa_ci'))} (95% confidence interval, Olofsson et al. 2014)")
    s += "."
    if last.get("independent") is False:
        s += (" This sample had already been used for an earlier assessment or for training, so the figure is "
              "not an independent estimate and is likely optimistic. Report the accuracy from a fresh sample "
              "instead.")
    out.append(s)

    indep = [it for it in iters if it.get("independent") is not False]
    seq = indep if len(indep) >= 2 else iters
    if len(seq) >= 2:
        v = [(it["oa_strat"] if it.get("oa_strat") is not None else it["oa"]) for it in seq]
        d = v[-1] - v[0]
        trend = "rose" if d > 0.005 else ("fell" if d < -0.005 else "stayed about the same")
        scope = (f"the {len(seq)} iterations scored on independent samples" if seq is indep and len(indep) < len(iters)
                 else f"{len(seq)} assessed iterations")
        s = (f"Across {scope}, overall accuracy {trend} from {_pct(v[0])} "
             f"(iteration {seq[0]['n']}) to {_pct(v[-1])} (iteration {seq[-1]['n']})")
        s += f", a change of {d * 100:+.1f} percentage points." if trend != "stayed about the same" else "."
        steps = [(v[i] - v[i - 1], seq[i]["n"]) for i in range(1, len(v))]
        big = max(steps, key=lambda t: abs(t[0]))
        if len(steps) > 1 and abs(big[0]) >= 0.01:
            s += f" The largest step was in iteration {big[1]} ({big[0] * 100:+.1f} points)."
        cis = [it.get("oa_ci") for it in seq if it.get("oa_ci")]
        if cis and abs(d) < max(cis):
            s += (" The change is smaller than the confidence interval, so the iterations cannot be told apart "
                  "with confidence from these samples.")
        out.append(s)
        # classes that moved
        first = seq[0]
        moved_up, moved_down = [], []
        for c, ua1 in last.get("ua", {}).items():
            ua0 = first.get("ua", {}).get(c)
            pa0, pa1 = first.get("pa", {}).get(c), last.get("pa", {}).get(c)
            if None in (ua0, ua1, pa0, pa1):
                continue
            dm = ((ua1 + pa1) - (ua0 + pa0)) / 2
            if dm >= 0.05:
                moved_up.append((dm, c))
            elif dm <= -0.05:
                moved_down.append((dm, c))
        if moved_up or moved_down:
            parts = []
            if moved_up:
                parts.append("improved most for " + ", ".join(f"{_esc(c)} ({d * 100:+.0f} points)"
                                                             for d, c in sorted(moved_up, reverse=True)[:3]))
            if moved_down:
                parts.append("slipped for " + ", ".join(f"{_esc(c)} ({d * 100:+.0f} points)"
                                                       for d, c in sorted(moved_down)[:3]))
            out.append("Averaging user's and producer's accuracy, the classification " + " and ".join(parts) + ".")
    elif len(iters) == 1:
        out.append("Only one iteration has been assessed, so there is no progression to describe yet.")

    # weakest class and its main confusion
    ua, pa = last.get("ua", {}), last.get("pa", {})
    scored = [(min(v for v in (ua.get(c), pa.get(c)) if v is not None), c)
              for c in set(ua) | set(pa) if any(v is not None for v in (ua.get(c), pa.get(c)))]
    if scored:
        low, c = min(scored)
        s = (f"The weakest class is {_esc(c)}, with user's accuracy {_pct(ua.get(c), 0)} and producer's accuracy "
             f"{_pct(pa.get(c), 0)}.")
        m = last.get("matrix")
        try:
            if m is not None and c in m.index and c in m.columns:
                row = m.loc[c].drop(labels=[c], errors="ignore")   # mapped as c, really something else
                col = m[c].drop(labels=[c], errors="ignore")       # really c, mapped as something else
                if row.sum() > 0 and row.max() >= col.max():
                    s += (f" Most of its errors are {_esc(row.idxmax())} mapped as {_esc(c)} "
                          f"({int(row.max())} points).")
                elif col.sum() > 0:
                    s += (f" Most of its errors are {_esc(c)} mapped as {_esc(col.idxmax())} "
                          f"({int(col.max())} points).")
        except Exception:
            pass
        out.append(s)
    # thin classes
    m = last.get("matrix")
    try:
        if m is not None:
            ref = {c: int(m[c].sum()) for c in m.columns if c in ua}
            thin = [c for c, n in ref.items() if n < 10]
            if thin:
                out.append("Fewer than 10 reference points fall in " + ", ".join(_esc(c) for c in thin)
                           + ", so their class accuracies are uncertain; a stratified sample with a higher "
                             "minimum per class would firm them up.")
    except Exception:
        pass
    reused = [it["n"] for it in iters if it.get("independent") is False]
    if reused and not (last.get("independent") is False and len(reused) == 1):
        many = len(reused) > 1
        names = ", ".join(str(n) for n in reused[:-1]) + (" and " if many else "") + str(reused[-1])
        out.append(f"Iteration{'s' if many else ''} {names} {'were' if many else 'was'} scored on "
                   f"{'samples' if many else 'a sample'} that had already guided training or been scored before; "
                   f"{'they are' if many else 'it is'} shown for comparison but not as an independent estimate.")
    return out


# ----------------------------------------------------------------------------------
# Layout
# ----------------------------------------------------------------------------------
CSS = """
body { font-family: Arial, Helvetica, sans-serif; font-size: 10pt; color: #191919; }
h1 { font-size: 24pt; font-weight: bold; margin: 0 0 14px 0; }
h2 { font-size: 13pt; font-weight: bold; margin: 18px 0 6px 0; }
p { margin: 4px 0 8px 0; line-height: 140%; }
.cap { font-size: 9.5pt; color: #333333; text-align: center; margin: 4px 0 14px 0; }
.fig { line-height: 100%; margin: 6px 0 0 0; }
.muted { color: #666666; }
.small { font-size: 8pt; color: #555555; }
table.gal td { line-height: 100%; }
table.kv td { padding: 2px 18px 2px 0; }
table.kv td.k { color: #333333; }
table.grid { border-collapse: collapse; }
table.grid th { background-color: #f2f2f2; font-weight: bold; padding: 4px 8px; border: 1px solid #999999; }
table.grid td { padding: 3px 8px; border: 1px solid #999999; }
td.num { text-align: right; }
.sw { font-size: 11pt; }
"""


class _Doc:
    def __init__(self, break_before=()):
        self.break_before = set(break_before)
        self.parts = []
        self.images = {}
        self.fig = 0
        self.tab = 0

    def add(self, s):
        self.parts.append(s)

    def page(self, title, new_page=False):
        """ A section heading. Sections flow on from the previous one; write_pdf moves a
        heading to the next page when it would sit near the bottom of a page. """
        new_page = new_page or title in self.break_before
        style = "page-break-before: always;" if new_page else "margin-top: 26px;"
        self.add(f'<h1 style="{style}">{_esc(title)}</h1>')

    def image(self, img, width_pt, caption=None):
        if img is None:
            return
        key = f"img{len(self.images)}"
        self.images[key] = img
        h_pt = width_pt * img.height() / max(1, img.width())
        if h_pt > MAX_FIG_H_PT:                     # tall images are fitted by height instead
            width_pt, h_pt = width_pt * MAX_FIG_H_PT / h_pt, MAX_FIG_H_PT
        self.add(f'<p align="center" class="fig"><img src="{key}" width="{int(width_pt * PX)}" height="{int(h_pt * PX)}"></p>')
        if caption:
            self.fig += 1
            self.add(f'<p class="cap">Fig. {self.fig}. {caption}</p>')

    def kv(self, d, cols=1):
        items = [(k, v) for k, v in d.items() if v not in (None, "")]
        if cols == 2:
            half = (len(items) + 1) // 2
            left, right = items[:half], items[half:]
            rows = []
            for i in range(half):
                a = left[i]
                b = right[i] if i < len(right) else ("", "")
                rows.append(f'<tr><td class="k">{_esc(a[0])}:</td><td>{_esc(a[1])}</td><td width="30"></td>'
                            f'<td class="k">{_esc(b[0])}{":" if b[0] else ""}</td><td>{_esc(b[1])}</td></tr>')
        else:
            rows = [f'<tr><td class="k">{_esc(k)}:</td><td>{_esc(v)}</td></tr>' for k, v in items]
        self.add('<table class="kv" cellspacing="0">' + "".join(rows) + "</table>")

    def grid(self, head, rows, caption=None, num_cols=()):
        h = "".join(f"<th>{_esc(x)}</th>" for x in head)
        body = []
        for r in rows:
            cells = []
            for j, x in enumerate(r):
                cls = ' class="num"' if j in num_cols else ""
                cells.append(f"<td{cls}>{x}</td>")
            body.append("<tr>" + "".join(cells) + "</tr>")
        self.add('<table class="grid" align="center" cellspacing="0" cellpadding="3" border="1">'
                 f"<tr>{h}</tr>{''.join(body)}</table>")
        if caption:
            self.tab += 1
            self.add(f'<p class="cap">Table {self.tab}. {caption}</p>')


def _swatch(color):
    return f'<span class="sw" style="color: {color};">&#9632;</span>'


def build_html(data, break_before=()):
    d = _Doc(break_before)
    # --- cover ---
    d.add(f'<p align="center" style="margin-top: 40px;"><span style="font-size: 26pt; font-weight: bold;">'
          f'{_esc(A.APP_NAME)}</span></p>')
    d.add(f'<p align="center"><b>{_esc(data["title"])}</b><br><b>{_esc(data["date"])}</b></p>')
    cover = data.get("map_img") or data.get("ortho_img")
    if cover is not None:
        d.add("<p><br></p>")
        d.image(cover, 460)
    if data.get("workspace"):
        d.add(f'<p align="center" class="muted">{_esc(os.path.basename(data["workspace"]))}</p>')

    # --- input data ---
    d.page("Input Data", new_page=True)
    d.image(data.get("ortho_img"), 420, "Orthomosaic used for the classification.")
    d.kv(data["input"], cols=2 if len(data["input"]) > 6 else 1)

    # --- segmentation and features ---
    d.page("Segmentation and Features")
    d.add("<h2>Segmentation</h2>")
    d.kv(data["segmentation"])
    f = data["features"]
    d.add("<h2>Features</h2>")
    d.add(f"<p>Each segment is described by {f['count']} color, texture, shape"
          f"{' and height' if data['input'].get('DSM') else ''} features"
          + (f", plus deep appearance features from {_esc(f['backbone'] or 'DINOv2')}" if f["deep"] else "")
          + ".</p>")
    names = [n for n in f["names"] if not str(n).startswith("deep_")]
    if names:
        d.add(f'<p class="muted">{_esc(", ".join(map(str, names)))}</p>')

    # --- feature gallery ---
    tiles = data.get("gallery") or []
    if tiles:
        d.page("What the Classifier Sees")
        f = data["features"]
        total = f["count"] + (f.get("n_deep") or 0)
        txt = (f"Every segment reaches the Random Forest as a row of {total} numbers: {f['count']} hand-crafted "
               "measures of color, texture, shape" + (" and height" if data["input"].get("DSM") else ""))
        if f.get("deep"):
            dims = sorted(set(f["deep_dims"].values()))
            scales = " and ".join(f"a {k}" for k in f["deep_dims"])
            txt += (f", plus {f['n_deep']} deep appearance features from {_esc(f['backbone'])}. "
                    f"{_esc(f['backbone'])} is a vision model trained on millions of images without labels. "
                    f"For each segment it looks at the image around it, in {scales} patch, and describes its "
                    f"appearance with {'/'.join(map(str, dims))} numbers per patch. The first 10 principal "
                    f"components of each patch size go into the classifier, next to the hand-crafted measures.")
        elif f.get("deep_computed"):
            txt += (f". Deep appearance features from {_esc(f['backbone'])} were computed for Discover Classes "
                    "and are shown below, but this classifier was trained without them.")
        else:
            txt += (". Deep appearance features (DINOv2, or a DINOv3 model you supply) are optional and were not "
                    "used in this run; tick Appearance in Discover Classes to add them.")
        d.add(f"<p>{txt}</p>")
        win = data.get("gallery_m")
        d.add('<p class="muted">Each tile shows the same window of the map'
              + (f" ({win:,.0f} × {win:,.0f} m)" if win else "")
              + ". Single-color tiles run from light (low) to dark (high), stretched over the segments shown. "
                "Deep-feature tiles show the first three principal components as red, green and blue.</p>")
        cells = []
        for t in tiles:
            key = f"img{len(d.images)}"
            d.images[key] = t["img"]
            wpt = 104 * PX
            hpt = wpt * t["img"].height() / max(1, t["img"].width())
            cells.append(f'<td align="center" valign="top" width="25%"><img src="{key}" width="{int(wpt)}" '
                         f'height="{int(hpt)}"><br><b>{_esc(t["title"])}</b><br>'
                         f'<span class="small">{_esc(t["desc"])}</span></td>')
        rows = ["<tr>" + "".join(cells[i:i + 4]) + "</tr>" for i in range(0, len(cells), 4)]
        d.add('<table width="100%" cellspacing="0" cellpadding="5" class="gal">' + "".join(rows) + "</table>")
        d.fig += 1
        d.add(f'<p class="cap">Fig. {d.fig}. Features of one window of the map, per segment.</p>')

    # --- classes and classification ---
    d.page("Classification")
    d.image(data.get("map_img"), 420, "Final classified map.")
    rows = []
    for r in data["classes"]:
        rows.append([f"{_swatch(r['color'])} {_esc(r['name'])}", _num(r["samples"]),
                     "–" if r["area_ha"] is None else f"{r['area_ha']:,.2f}", _pct(r["share"])])
    d.grid(["Class", "Training segments", "Mapped area (ha)", "Share"], rows,
           "Classes, training samples and mapped area.", num_cols=(1, 2, 3))
    d.kv(data["classification"])

    # --- validation samples ---
    if data.get("samples") or data.get("fieldlabel"):
        d.page("Validation Samples")
        if data.get("samples"):
            rows = []
            for s in data["samples"]:
                parts = []
                if s.get("scored_in"):
                    parts.append("scored in " + ", ".join(f"#{n}" for n in s["scored_in"]))
                if s.get("promoted"):
                    parts.append("used for training")
                status = "; ".join(parts) or s.get("status") or ""
                rows.append([_esc(s.get("name")), _esc(s.get("design") or "–"), _num(s.get("n_points")),
                             _num(s.get("n_labelled")), _esc(status or "–")])
            d.grid(["Sample", "Design", "Points", "Labeled", "Status"], rows,
                   "Validation samples drawn in this workspace.", num_cols=(2, 3))
        if data.get("fieldlabel"):
            rows = []
            for s in data["fieldlabel"]:
                rows.append([_esc(s["name"]), _num(s["points"]), _num(s["agreed"]), _num(s["review"]),
                             f"{s['active_helpers']} of {s['helpers']}", _pct(s["agreement"]),
                             "–" if s["median_s"] is None else f"{s['median_s']:.1f} s",
                             _esc(s["status"] or "")])
            d.grid(["Field Labeling set", "Points", "Agreed", "Needed review", "Helpers", "Agreement",
                    "Median time", "Status"], rows,
                   "Blind labeling by helpers. Agreement is between helpers on the points shared by all.",
                   num_cols=(1, 2, 3, 5, 6))

    # --- accuracy ---
    iters = data.get("iterations") or []
    d.page("Accuracy Assessment")
    if not iters:
        d.add("<p>No accuracy assessment has been run.</p>")
    else:
        last = iters[-1]
        summary = {"Iteration": f"#{last['n']} ({last.get('time') or ''})",
                   "Validation sample": last["sample"],
                   "Reference points": _num(last.get("n_labeled")),
                   "Overall accuracy": _pct(last["oa"])}
        if last.get("oa_strat") is not None:
            summary["Area-weighted overall accuracy"] = f"{_pct(last['oa_strat'])} ± {_pct(last.get('oa_ci'))} (95% CI)"
        if last.get("independent") is False:
            summary["Independence"] = "not independent (sample used before)"
        d.kv(summary)
        img = last.get("image")
        if isinstance(img, QImage) and not img.isNull():
            d.image(img, 470, "Error matrix of the final map (rows: map, columns: reference).")
        classes = [r["name"] for r in data["classes"]]
        d.image(ua_pa_chart(classes, last.get("ua", {}), last.get("pa", {})), 440,
                "User's and producer's accuracy per class, final map.")

        d.page("Accuracy Progression")
        d.image(progression_chart(iters), 440,
                "Overall accuracy by iteration (area-weighted where the sample is stratified, with its 95% CI). "
                "A hollow marker is a sample that was not independent.")
        rows = []
        for it in iters:
            rows.append([f"#{it['n']}", _esc(it.get("time") or ""), _esc(it["sample"]), _num(it["train"]),
                         _num(it.get("n_labeled")), _pct(it["oa"]),
                         "–" if it.get("oa_strat") is None else f"{_pct(it['oa_strat'])} ± {_pct(it.get('oa_ci'))}",
                         "yes" if it.get("independent") is not False else "no"])
        d.grid(["Iteration", "Date", "Sample", "Training segments", "Points", "Overall", "Area-weighted",
                "Independent"], rows, "Accuracy by iteration.", num_cols=(3, 4, 5, 6))
        d.image(area_chart(data["classes"]), 420, "Mapped area per class, final map.")

    d.page("Discussion")
    for para in data.get("discussion") or []:
        d.add(f"<p>{para}</p>")
    d.add('<p class="muted" style="margin-top: 14px;">Written by Lite Classify from the numbers above. '
          "Check it against your own reading of the error matrix before publishing.</p>")

    # --- parameters ---
    d.page("Processing Parameters", new_page=True)
    sections = [("General", {"Software": data["version"], "Report created": data["generated"],
                             "Workspace": data.get("workspace") or "–"}),
                ("Input", data["input"]), ("Segmentation", data["segmentation"]),
                ("Classification", data["classification"]), ("System", data["system"]),
                ("Packages", data["versions"])]
    rows = []
    for title, kv in sections:
        rows.append(f'<tr><td colspan="2"><b>{_esc(title)}</b></td></tr>')
        for k, v in kv.items():
            rows.append(f'<tr><td style="padding-left: 16px;">{_esc(k)}</td><td>{_esc(v)}</td></tr>')
    d.add('<table class="kv" cellspacing="0" width="100%">' + "".join(rows) + "</table>")
    return "<html><head><style>" + CSS + "</style></head><body>" + "".join(d.parts) + "</body></html>", d.images


def write_pdf(data, path):
    """ Lays the report out on A4 pages and writes it to path. The document is laid out in
    points (a 72 dpi layout device), then drawn page by page onto the PDF with a footer. """
    writer = QPdfWriter(path)
    writer.setPageLayout(QPageLayout(QPageSize(QPageSize.A4), QPageLayout.Portrait,
                                     QMarginsF(18, 16, 18, 14), QPageLayout.Millimeter))
    writer.setResolution(300)
    writer.setTitle(f"{A.APP_NAME} {data['title']}")
    writer.setCreator(data["version"])
    body = writer.pageLayout().paintRect(QPageLayout.Point)     # printable area in points
    footer_h = 22.0
    # Laid out at 96 dpi (Qt's own default, which its image handler assumes), so
    # one layout unit is 1/96 inch; sizes in the HTML are given in points and converted.
    layout_dev = QImage(4, 4, QImage.Format_RGB32)
    layout_dev.setDotsPerMeterX(3780)
    layout_dev.setDotsPerMeterY(3780)
    page_w, page_h = body.width() * PX, (body.height() - footer_h) * PX

    def lay_out(break_before):
        html_text, images = build_html(data, break_before)
        doc = QTextDocument()
        doc.documentLayout().setPaintDevice(layout_dev)
        doc.setDocumentMargin(0)
        doc.setDefaultFont(_font_pt(9.5))
        for key, img in images.items():
            doc.addResource(QTextDocument.ImageResource, QUrl(key), img)
        doc.setHtml(html_text)
        doc.setPageSize(QSizeF(page_w, page_h))
        return doc

    # Sections flow on; a heading that would sit at the foot of a page starts the next
    # one instead. Each move shifts what follows, so lay out again until it settles.
    breaks = []
    doc = lay_out(breaks)
    for _ in range(12):
        move = [t for t in _headings_to_move(doc, page_h) if t not in breaks]
        if not move:
            break
        breaks.append(move[0])
        doc = lay_out(breaks)
    pages = doc.pageCount()
    scale = writer.resolution() / 96.0
    p = QPainter(writer)
    p.setRenderHint(QPainter.Antialiasing)
    p.setRenderHint(QPainter.SmoothPixmapTransform)
    foot_font = QFont("Arial")
    foot_font.setPointSizeF(7.5)                                # resolved at the PDF's own dpi
    for i in range(pages):
        if i:
            writer.newPage()
        p.save()
        p.scale(scale, scale)
        p.translate(0, -i * page_h)
        doc.drawContents(p, QRectF(0, i * page_h, page_w, page_h))
        p.restore()
        if i:                                                    # no footer on the cover
            y = (body.height() - footer_h + 8) * PX * scale
            right = page_w * scale
            p.setPen(QPen(QColor(GRID), 2))
            p.drawLine(QPointF(0, y), QPointF(right, y))
            p.setFont(foot_font)
            p.setPen(QColor(INK_2))
            r = QRectF(0, y + 6, right, (footer_h - 8) * PX * scale - 6)
            p.drawText(r, Qt.AlignLeft | Qt.AlignVCenter, f"{A.APP_NAME} {data['title']}")
            p.drawText(r, Qt.AlignRight | Qt.AlignVCenter, f"Page {i + 1} of {pages}")
    p.end()
    return path


def _headings_to_move(doc, page_h, bottom_share=0.22):
    """ Section headings that land in the bottom part of a page (cut off from what follows). """
    layout = doc.documentLayout()
    out = []
    block = doc.begin()
    while block.isValid():
        if block.blockFormat().headingLevel() == 1:
            off = layout.blockBoundingRect(block).top() % page_h
            if off > page_h * (1 - bottom_share):
                out.append(block.text().strip())
        block = block.next()
    return out


def _font_pt(pt):
    f = QFont("Arial")
    f.setPointSizeF(pt)
    return f
