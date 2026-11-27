#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared Xenium 8 v4 utilities for protein images, masks, and cell-level statistics.

Changes since v3
  * get_mask dispatches by file type.
      Masks (TIFF or NPY) use their native grid if its side length divides SZ, or nearest-neighbor resampling to POINT_GRID otherwise.
      Point tables (CSV, TSV, TXT, or Parquet) can span multiple files. Label and coordinate columns are detected automatically.
      The coordinate extent distinguishes global micrometers, ROI-local pixels, and ROI-local micrometers before rasterization.
      BOMS NPZ files and Baysor polygon JSON files use the v3 loaders.
  * Cross-correlate cell-center density maps to check registration against ground truth. Skip a mask if the best shift exceeds 5 µm or transposing it improves alignment.
    Foreground overlap largely reflects cell size differences, which makes it unsuitable for this registration check.
  * For a single point table, compare the (x, y) and (y, x) interpretations and keep the better-aligned one.
  * Run python common.py --check to report input files, loaders, grids, and registration for each method.
Protein and transcript loading, cell_table, and protein_identity use the same logic as v3.
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import tifffile
import zarr
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from panel import (MORPH, TXF, X0, Y0, SZ, PX, MARK, LINEAGES, CASES, POS_AREA_FRAC,
                   SPASEG, DS_TAGS, PATH_OVERRIDE, LEGACY_PATHS, METHOD_SPEC, METHODS,
                   POINT_GRID, GT_TIF, GT_LEGACY, DISPLAY, EXCLUDE)


def log(*a):
    print(*a, flush=True)


# =====================================================================
# Protein images and transcripts
# =====================================================================
def read_ch(name, step=1):
    st = tifffile.imread(os.path.join(MORPH, name + ".ome.tif"),
                         aszarr=True, key=0, is_ome=False)
    z = zarr.open(st, mode="r")
    a = z[Y0:Y0 + SZ:step, X0:X0 + SZ:step] if z.ndim == 2 \
        else z[0, Y0:Y0 + SZ:step, X0:X0 + SZ:step]
    return np.asarray(a, dtype=np.float32)


def protein_pos(chname):
    img = read_ch(chname)
    thr = threshold_otsu(img[::4, ::4])
    pos = ndi.binary_opening(img > thr, structure=np.ones((3, 3)))
    lbl, n = ndi.label(pos)
    sizes = ndi.sum(pos, lbl, range(1, n + 1))
    keep = np.isin(lbl, np.nonzero(sizes >= 50)[0] + 1)
    log(f"  {chname}: otsu={thr:.0f}, positive area={100*keep.mean():.2f}%")
    return keep


def down_frac(b, f):
    if f == 1:
        return b.astype(np.float32)
    h = b.shape[0] // f * f
    w = b.shape[1] // f * f
    x = b[:h, :w].astype(np.float32)
    return x.reshape(h // f, f, w // f, f).mean((1, 3))


def load_transcripts():
    """Return gene labels, ROI x/y pixels, lineage masks, and expected background per lineage."""
    tx = pd.read_parquet(TXF)
    g = tx["gene"].astype(str).values
    tix = tx["x_um"].values / PX - X0
    tiy = tx["y_um"].values / PX - Y0
    k = (tix >= 0) & (tix < SZ) & (tiy >= 0) & (tiy < SZ)
    g, tix, tiy = g[k], tix[k], tiy[k]
    gm = {a: np.isin(g, b) for a, b in MARK.items()}
    tot = sum(gm[a].sum() for a in LINEAGES)
    expect = {a: gm[a].sum() / max(tot, 1) for a in LINEAGES}
    log(f"  Transcripts: {len(g)}")
    for a in LINEAGES:
        log(f"    {a:8s} {gm[a].sum():7d}  {100*gm[a].mean():5.2f}% of all"
            f"   {100*expect[a]:5.1f}% of lineage")
    return g, tix, tiy, gm, expect


# =====================================================================
# Find segmentation results
# =====================================================================
_INDEX = None
DATA_EXT = (".tif", ".tiff", ".npy", ".npz", ".csv", ".csv.gz", ".tsv", ".txt",
            ".parquet", ".json", ".geojson")


def _index(root):
    out = []
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if not d.startswith(".") and not d.endswith(".zarr")]
        for f in fns:
            p = os.path.join(dp, f)
            if p.lower().endswith(DATA_EXT):
                out.append(p)
    return out


def _pick(cands, spec):
    for pat in spec["prefer"]:
        hit = [p for p in cands if re.search(pat, os.path.basename(p), re.I)]
        if hit:
            return sorted(hit) if spec.get("multi") and not hit[0].lower().endswith((".tif", ".tiff")) \
                else [sorted(hit, key=lambda q: (len(q), q))[0]]
    return []


_MASKLIKE = re.compile(r"mask|_seg\.npy$|pred|label", re.I)


def _excluded(path, spec):
    """Apply exclude to all files, for example to separate Cellpose-SAM from Cellpose-3.
    Apply exclude_nonmask to filenames that look like images or probability maps."""
    low, base = path.lower(), os.path.basename(path)
    if spec.get("exclude") and re.search(spec["exclude"], low):
        return True
    if spec.get("exclude_nonmask") and re.search(spec["exclude_nonmask"], low) and not _MASKLIKE.search(base):
        return True
    return False


def resolve_paths(name):
    """Return paths and their source. Prefer PATH_OVERRIDE, then search SPASEG, then try LEGACY_PATHS."""
    spec = METHOD_SPEC[name]
    if name in PATH_OVERRIDE:
        p = PATH_OVERRIDE[name]
        if os.path.isfile(p):
            return [p], "configured file"
        if os.path.isdir(p):
            cands = [q for q in _index(p) if not _excluded(q, spec)]
            hit = _pick(cands, spec)
            if hit:
                return hit, "configured directory"
    global _INDEX
    if _INDEX is None:
        _INDEX = _index(SPASEG) if os.path.isdir(SPASEG) else []
    cands = []
    for p in _INDEX:
        low = p.lower()
        if not any(k in low for k in spec["keys"]):
            continue
        if _excluded(p, spec):
            continue
        if not any(t in low for t in DS_TAGS):
            continue
        cands.append(p)
    hit = _pick(cands, spec)
    if hit:
        return hit, "SpaSegBench"
    p = LEGACY_PATHS.get(name)
    if p and os.path.exists(p):
        return [p], "legacy path"
    return [], "not found"


# =====================================================================
# Load masks, point tables, NPZ data, and polygons
# =====================================================================
def _normalize_grid(m):
    """Use nearest-neighbor resampling to POINT_GRID when the grid side length does not divide SZ."""
    if isinstance(m, np.ndarray) and m.dtype == object and m.ndim == 0:   # Cellpose/GeneSegNet *_seg.npy
        d = m.item()
        m = d.get("masks", d.get("mask")) if isinstance(d, dict) else d
    m = np.squeeze(np.asarray(m))
    if m.dtype.kind == "f":
        if not np.allclose(m[::50, ::50], np.round(m[::50, ::50])):
            raise ValueError(f"Floating-point array ({m.dtype}) looks like an image or probability map. Set a label mask in PATH_OVERRIDE.")
    if m.ndim == 3:
        m = m[0] if m.shape[0] < 5 else m[..., 0]
    m = m.astype(np.int64)
    if m.shape[0] == m.shape[1] and SZ % m.shape[0] == 0:
        return m, f"Grid {m.shape[0]} ({SZ // m.shape[0]}x downsampling)"
    if abs(m.shape[0] / m.shape[1] - 1) > 0.02:
        log(f"    [Warning] Nonsquare mask {m.shape}. Treating it as covering the entire ROI.")
    r = np.linspace(0, m.shape[0] - 1, POINT_GRID).round().astype(int)
    c = np.linspace(0, m.shape[1] - 1, POINT_GRID).round().astype(int)
    return m[np.ix_(r, c)], f"Grid {m.shape}: nearest-neighbor resampling to {POINT_GRID}"


def _points_to_mask(xu, yu, cellid, size=POINT_GRID):
    """Rasterize points given x and y in global micrometers."""
    ix = np.clip(((xu / PX - X0) / SZ * size).astype(int), 0, size - 1)
    iy = np.clip(((yu / PX - Y0) / SZ * size).astype(int), 0, size - 1)
    lab = np.zeros((size, size), dtype=np.int32)
    lab[iy, ix] = cellid.astype(np.int32)
    return np.where(lab > 0, lab, ndi.grey_dilation(lab, size=3))


def _to_global_um(x, y):
    """Infer the coordinate system from its range and convert to global micrometers."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    gx0, gy0, side = X0 * PX, Y0 * PX, SZ * PX
    inx = np.nanmean((x >= gx0 - 50) & (x <= gx0 + side + 50))
    iny = np.nanmean((y >= gy0 - 50) & (y <= gy0 + side + 50))
    if inx > 0.9 and iny > 0.9:
        return x, y, "global µm"
    if np.nanmax(x) > side * 1.1 or np.nanmax(y) > side * 1.1:
        return gx0 + x * PX, gy0 + y * PX, "ROI-local pixels (×0.2125)"
    return gx0 + x, gy0 + y, "ROI-local µm"


LABEL_COLS = ["cell", "cell_id", "assignment", "Cellist", "label", "seg", "ensembled_cells",
              "predicted_cells", "cell_index_pred", "segmentation"]
X_COLS = ["x_location", "global_x", "x", "x_um", "x_global"]
Y_COLS = ["y_location", "global_y", "y", "y_um", "y_global"]
UNASSIGNED = {"", "nan", "None", "background", "UNASSIGNED", "-1", "0", "NaN"}


def _read_table(p):
    if p.endswith(".parquet"):
        return pd.read_parquet(p)
    sep = "\t" if re.search(r"\.(tsv|txt)(\.gz)?$", p) else ","
    t = pd.read_csv(p, sep=sep, low_memory=False)
    if t.shape[1] == 1 and sep == ",":
        t = pd.read_csv(p, sep="\t", low_memory=False)
    return t


def _find_prep_meta(paths):
    d = os.path.dirname(paths[0])
    for _ in range(4):
        for f in glob.glob(os.path.join(d, "**", "prep_meta.json"), recursive=True)[:1]:
            try:
                return json.load(open(f)), f
            except Exception:
                pass
        d = os.path.dirname(d)
    return {}, None


def _unit_px(paths, spec):
    """Read coordinate units in ROI pixels and axis order from gem_bin and gem_xy_order in nearby prep_meta.json."""
    meta, f = _find_prep_meta(paths)
    x_is_row = meta.get("gem_xy_order") == "row_col"
    if meta.get("gem_bin"):
        return float(meta["gem_bin"]), f"prep_meta.json gem_bin={meta['gem_bin']}" + \
            (", x is the row index" if x_is_row else ""), x_is_row
    if spec.get("unit_px"):
        return float(spec["unit_px"]), f"unit_px={spec['unit_px']}", x_is_row
    return None, "", x_is_row


def _points_mask(paths, spec=None):
    spec = spec or {}
    unit, unit_src, x_is_row = _unit_px(paths, spec) if spec.get("unit_px") else (None, "", False)
    xs, ys, ids, txs = [], [], [], []
    info = ""
    for k, p in enumerate(paths):
        t = _read_table(p)
        lc = next((c for c in LABEL_COLS if c in t.columns), None)
        xc = next((c for c in X_COLS if c in t.columns), None)
        yc = next((c for c in Y_COLS if c in t.columns), None)
        if None in (lc, xc, yc):
            raise KeyError(f"{p}: could not identify label and coordinate columns in {list(t.columns)[:15]}")
        raw = t[lc]
        numv = pd.to_numeric(raw, errors="coerce")
        s = np.where(numv.notna(), numv.fillna(0).astype(np.int64).astype(str), raw.astype(str))
        s = pd.Series(s, index=t.index)
        # Numeric labels <= 0 are unassigned. Keep string labels such as cell_0000000.
        ok = raw.notna().values & ~s.isin(UNASSIGNED).values & ~(numv.notna() & (numv <= 0)).values
        if "is_noise" in t.columns:
            ok &= ~t["is_noise"].astype(str).str.lower().isin(["true", "1"]).values
        if unit:
            if x_is_row:                     # In GEM row/column order, x is the row index.
                xc, yc = yc, xc
            gx = X0 * PX + t[xc].values.astype(float) * unit * PX
            gy = Y0 * PX + t[yc].values.astype(float) * unit * PX
            frame = f"ROI-local, 1 unit = {unit:g} pixels ({unit_src})"
            tx_ = X0 * PX + t[yc].values.astype(float) * unit * PX
            ty_ = Y0 * PX + t[xc].values.astype(float) * unit * PX
        else:
            gx, gy, frame = _to_global_um(t[xc].values, t[yc].values)
            if k == 0:
                tx_, ty_, tframe = _to_global_um(t[yc].values, t[xc].values)   # Transposed candidate.
        xs.append(gx[ok]); ys.append(gy[ok]); txs.append(None if k else (tx_, ty_, ok))
        ids.append((f"{k}|" + s[ok]).to_numpy())               # Keep IDs unique across files.
        info = f"Point table with {len(paths)} files, label column {lc}, coordinates {xc}/{yc} ({frame})"
    x, y, cid = np.concatenate(xs), np.concatenate(ys), np.concatenate(ids)
    if not len(cid):
        raise ValueError("No assigned transcripts in the point table")
    codes = pd.factorize(cid)[0] + 1
    m = _points_to_mask(x, y, codes)
    # For a single file, choose the axis order that aligns better with ground truth.
    if len(paths) == 1 and _gt():
        tx_, ty_, ok0 = txs[0]
        mT = _points_to_mask(tx_[ok0], ty_[ok0], codes)
        a, aT = align_stats(m), align_stats(mT)
        if aT["r0"] > a["r0"] * 1.2 and aT["shift_um"] <= MAX_SHIFT_UM:
            return mT, info + f", interpreted as (y, x) (GT correlation {aT['r0']:.3f} > {a['r0']:.3f})" \
                + f", {codes.max():,} cells mapped to grid {POINT_GRID}"
    return m, info + f", {codes.max():,} cells mapped to grid {POINT_GRID}"


def _boms_mask(p):
    z = np.load(p, allow_pickle=True)
    seg = z["seg"]; k = seg > 0
    gx, gy, frame = _to_global_um(z["x"][k], z["y"][k])
    return _points_to_mask(gx, gy, seg[k]), f"BOMS NPZ ({frame}), grid {POINT_GRID}"


def _polygon_mask(p, size=POINT_GRID):
    from matplotlib.path import Path as MplPath
    feats = json.load(open(p))["features"]
    lab = np.zeros((size, size), dtype=np.int32)
    n_ok = 0
    for k, ft in enumerate(feats, start=1):
        try:
            coords = np.asarray(ft["geometry"]["coordinates"][0], dtype=float)
        except Exception:
            continue
        gx = (coords[:, 0] / PX - X0) / SZ * size
        gy = (coords[:, 1] / PX - Y0) / SZ * size
        x0i, x1i = int(max(gx.min(), 0)), int(min(gx.max() + 1, size))
        y0i, y1i = int(max(gy.min(), 0)), int(min(gy.max() + 1, size))
        if x1i <= x0i or y1i <= y0i:
            continue
        sy, sx = np.mgrid[y0i:y1i, x0i:x1i]
        inside = MplPath(np.c_[gx, gy]).contains_points(np.c_[sx.ravel(), sy.ravel()])
        if inside.any():
            blk = lab[y0i:y1i, x0i:x1i]
            blk.flat[inside] = k
            n_ok += 1
    if n_ok <= 100:
        raise ValueError(f"Only {n_ok} cells rasterized from polygons. Check that the coordinates are global µm.")
    return lab, f"Polygon JSON, {n_ok:,} cells mapped to grid {size}"


def load_mask(name):
    """Return a label mask and a description of its source."""
    paths, src = resolve_paths(name)
    if not paths:
        raise FileNotFoundError("No segmentation results found")
    p = paths[0]
    low = p.lower()
    if low.endswith((".tif", ".tiff")):
        m, info = _normalize_grid(tifffile.imread(p))
    elif low.endswith(".npy"):
        m, info = _normalize_grid(np.load(p, allow_pickle=True))
    elif low.endswith(".npz"):
        m, info = _boms_mask(p)
    elif low.endswith((".json", ".geojson")):
        try:
            m, info = _polygon_mask(p)
        except Exception as e:
            alt = os.path.join(os.path.dirname(p), "segmentation.csv")
            if not os.path.exists(alt):
                raise
            log(f"    Polygon loading failed ({e}). Falling back to {alt}.")
            m, info = _points_mask([alt], METHOD_SPEC[name])
            p = alt
    else:
        m, info = _points_mask(paths, METHOD_SPEC[name])
    return m, f"[{src}] {p}{'  (%d files total)' % len(paths) if len(paths) > 1 else ''}\n      {info}"


_GT = None
_GT_PATH = "unset"


def resolve_gt():
    """Resolve the ground-truth mask from panel.GT_TIF, SPASEG Xenium 8 results, or the legacy path."""
    global _GT_PATH, _INDEX
    if _GT_PATH != "unset":
        return _GT_PATH
    if GT_TIF and os.path.exists(GT_TIF):
        _GT_PATH = GT_TIF
        return _GT_PATH
    if _INDEX is None:
        _INDEX = _index(SPASEG) if os.path.isdir(SPASEG) else []
    pat = re.compile(r"(^|_)gt\.tiff?$|gt_cells\.npy$", re.I)
    c = [p for p in _INDEX if any(t in p.lower() for t in DS_TAGS) and pat.search(os.path.basename(p))]
    c.sort(key=lambda p: (0 if "cellpose" in p.lower() and "cellpose3" not in p.lower() else 1, len(p)))
    _GT_PATH = c[0] if c else (GT_LEGACY if os.path.exists(GT_LEGACY) else None)
    return _GT_PATH


def _read_any(p):
    return np.load(p) if p.endswith(".npy") else tifffile.imread(p)


ALIGN_GRID = 1250                     # Registration grid (1.7 µm per bin).
MAX_SHIFT_UM = 5.0                    # Maximum accepted registration shift.


def _down(m, n):
    r = np.linspace(0, m.shape[0] - 1, n).round().astype(int)
    c = np.linspace(0, m.shape[1] - 1, n).round().astype(int)
    return m[np.ix_(r, c)]


def _centroid_map(mask, n=ALIGN_GRID):
    """Return a cell-center density map for registration, independent of cell area."""
    m = _down(mask, min(mask.shape[0], POINT_GRID)) if mask.shape[0] > POINT_GRID else mask
    ys, xs = np.nonzero(m)
    lab = m[ys, xs]
    u, inv = np.unique(lab, return_inverse=True)
    cnt = np.bincount(inv)
    cy = np.bincount(inv, weights=ys) / cnt * n / m.shape[0]
    cx = np.bincount(inv, weights=xs) / cnt * n / m.shape[1]
    img = np.zeros((n, n), np.float32)
    np.add.at(img, (np.clip(cy.astype(int), 0, n - 1), np.clip(cx.astype(int), 0, n - 1)), 1)
    return ndi.gaussian_filter(img, 1.5), (cx, cy)


def _gt():
    global _GT
    if _GT is None:
        gp = resolve_gt()
        if gp is None:
            _GT = False
        else:
            g = np.squeeze(_read_any(gp))
            gm = _down(g, POINT_GRID) if g.shape[0] > POINT_GRID else g
            _GT = dict(fg=_down(g, ALIGN_GRID) > 0, cmap=_centroid_map(gm)[0])
    return _GT


def _xcorr(a, b):
    a = a - a.mean(); b = b - b.mean()
    c = np.fft.irfft2(np.fft.rfft2(a) * np.conj(np.fft.rfft2(b)), s=a.shape)
    return c / (np.sqrt((a ** 2).sum() * (b ** 2).sum()) + 1e-12)


def align_stats(mask):
    """Return registration statistics, or None when ground truth is unavailable.
      shift_um: best translation of method cell centers relative to GT (µm).
      r0 / rT: correlation without shifting and best correlation after transposition.
      hit: fraction of centers inside GT cells. chance is the GT foreground fraction."""
    G = _gt()
    if not G:
        return None
    cm, (cx, cy) = _centroid_map(mask)
    c = _xcorr(cm, G["cmap"])
    k = np.unravel_index(np.argmax(c), c.shape)
    n = ALIGN_GRID
    dy = k[0] if k[0] <= n // 2 else k[0] - n
    dx = k[1] if k[1] <= n // 2 else k[1] - n
    um = SZ * PX / n
    cT = _xcorr(cm.T, G["cmap"])
    ix = np.clip(cx.astype(int), 0, n - 1); iy = np.clip(cy.astype(int), 0, n - 1)
    return dict(shift_um=float(np.hypot(dx, dy) * um), dx_um=float(dx * um), dy_um=float(dy * um),
                peak=float(c.max()), r0=float(c[0, 0]), rT=float(cT.max()),
                hit=float(G["fg"][iy, ix].mean()), chance=float(G["fg"].mean()))


_CACHE = {}


def get_mask(name):
    if name not in _CACHE:
        m, info = load_mask(name)
        log(f"    {info}")
        fg = float((_down(m, ALIGN_GRID) > 0).mean())
        a = align_stats(m)
        if a is None:
            log(f"      Labels: {len(np.unique(m)) - 1:,}, foreground: {fg:.1%}. [Warning] No GT mask for registration.")
        else:
            log(f"      Labels: {len(np.unique(m)) - 1:,}, foreground: {fg:.1%} (GT: {a['chance']:.1%})"
                f", centers inside GT cells: {a['hit']:.1%} (chance: {a['chance']:.1%})")
            log(f"      Registration: best shift ({a['dx_um']:+.1f}, {a['dy_um']:+.1f}) µm, "
                f"correlation unshifted {a['r0']:.3f} / best {a['peak']:.3f} / transposed {a['rT']:.3f}")
            if a["shift_um"] > MAX_SHIFT_UM or a["rT"] > a["peak"] * 1.1:
                raise ValueError(f"Failed GT registration (best shift {a['shift_um']:.1f} µm"
                                 f"{', transposition improves alignment' if a['rT'] > a['peak'] * 1.1 else ''})")
        _CACHE[name] = m
    return _CACHE[name]


def all_methods():
    out = [m for m in METHODS if resolve_paths(m)[0] and m not in EXCLUDE]
    if EXCLUDE:
        log(f"  Excluded from analysis by panel.EXCLUDE: {[DISPLAY.get(m, m) for m in METHODS if m in EXCLUDE]}")
    return out


# =====================================================================
# Cell-level statistics
# =====================================================================
def cell_table(mask, tix, tiy, gm, posmap):
    f = SZ // mask.shape[0]
    px_um = PX * f
    scale = SZ / mask.shape[0]
    flat = mask.ravel()
    ok = flat > 0
    labels = np.unique(flat[ok])
    nl = len(labels)
    idx_map = np.zeros(int(mask.max()) + 1, dtype=np.int64)
    idx_map[labels] = np.arange(nl)
    npx = np.bincount(idx_map[flat[ok]], minlength=nl).astype(np.float32)
    ys, xs = np.nonzero(mask)
    cj = idx_map[mask[ys, xs]]
    cy = np.bincount(cj, weights=ys, minlength=nl) / np.clip(npx, 1, None)
    cx = np.bincount(cj, weights=xs, minlength=nl) / np.clip(npx, 1, None)
    cen_px = np.c_[cx * scale, cy * scale]
    cen_um = np.c_[(cen_px[:, 0] + X0) * PX, (cen_px[:, 1] + Y0) * PX]
    area_um2 = npx * (px_um ** 2)
    mx = np.clip((tix / scale).astype(int), 0, mask.shape[1] - 1)
    my = np.clip((tiy / scale).astype(int), 0, mask.shape[0] - 1)
    cid = mask[my, mx]
    ci = np.where(cid > 0, idx_map[np.clip(cid, 0, idx_map.size - 1)], -1)
    good = ci >= 0
    cnt = {a: np.bincount(ci[good & gm[a]], minlength=nl).astype(np.float32)
           for a in LINEAGES}
    pfrac = {}
    for cname in CASES:
        pf = down_frac(posmap[cname], f)
        h = min(pf.shape[0], mask.shape[0])
        w = min(pf.shape[1], mask.shape[1])
        sub = mask[:h, :w].ravel()
        sel = sub > 0
        pfr = np.bincount(idx_map[sub[sel]], weights=pf[:h, :w].ravel()[sel],
                          minlength=nl)
        cpx = np.bincount(idx_map[sub[sel]], minlength=nl).astype(np.float32)
        pfrac[cname] = pfr / np.clip(cpx, 1, None)
    return dict(mask=mask, labels=labels, idx_map=idx_map, nl=nl,
                cen_px=cen_px, cen_um=cen_um, area_um2=area_um2,
                npx=npx, cnt=cnt, pfrac=pfrac, mx=mx, my=my, ci=ci,
                f=f, px_um=px_um, scale=scale)


def protein_identity(tab):
    nl = tab["nl"]
    ident = np.full(nl, "none", dtype=object)
    for cname in CASES:
        ident[tab["pfrac"][cname] >= POS_AREA_FRAC] = cname
    ks = list(CASES)
    if len(ks) == 2:
        a, b = ks
        both = (tab["pfrac"][a] >= POS_AREA_FRAC) & (tab["pfrac"][b] >= POS_AREA_FRAC)
        ident[both] = np.where(tab["pfrac"][a][both] >= tab["pfrac"][b][both], a, b)
    return ident


# =====================================================================
if __name__ == "__main__" and "--check" in sys.argv:
    log(f"ROI origin: ({X0}, {Y0}) px = ({X0*PX:.1f}, {Y0*PX:.1f}) µm. Side length: {SZ} px = {SZ*PX:.1f} µm")
    log(f"GT mask: {resolve_gt() or 'not found, registration check skipped'}\n")
    for nm in METHODS:
        log(f"--- {DISPLAY.get(nm, nm)}")
        try:
            get_mask(nm)
            log("      -> available")
        except Exception as e:
            log(f"      -> unavailable: {type(e).__name__}: {e}")