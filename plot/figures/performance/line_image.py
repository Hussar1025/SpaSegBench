# -*- coding: utf-8 -*-
"""
Benchmark figures — Nature style, pale red / pale blue.

fig1a_quadrants_transcript / fig1b_quadrants_image
    One failure-mode cross per assay family, drawn on a strictly square panel
    so the four quadrants are geometrically equal, not merely equal in data
    units. Both axes are rank-transformed and rescaled to [-1, 1], which is
    what makes the quadrants equal-area in the first place: cell_ratio spans
    two orders of magnitude, so no linear or log axis could do it. Tick
    numerals and axis names are dropped — the quadrant labels carry the
    meaning and the medians are stated in the caption.
    The y metric differs by family because the two share no metric set:
    transcript methods emit no mask (so no Dice/IoU/AJI/PQ), image methods
    emit no transcript assignment (so no assignment accuracy).

fig2a / fig2b   one subplot per dataset, landscape rows
    Colour = method, plain white ground. Every panel is a closed box of
    uniform weight; left and bottom keep tick marks but no numerals, right and
    top are plain rules.

    Axis choice matters, and the obvious pairs are redundant: f1 x dice has
    spearman rho = 0.92, dq is numerically identical to f1, and sq has IQR
    0.051 because it averages only over TPs with IoU > 0.5. Image methods
    default to recall x precision — both medians sit near 0.55, so points
    straddle rather than pile up on one side, and F1 iso-lines are meaningful
    there. Transcript methods default to assign_accuracy x count_pearson
    (rho = +0.68), pairing an assignment-based axis with a count-based one;
    that panel keeps a dashed x = y guide, the image panel does not need one.

StarDist and StarDist (+15px) are merged: the dilation is a post-processing
variant of the same segmenter.

Dataset identity is hard-coded. Several IDs that look related are separate
datasets: xenium_5 is mouse brain, xenium_6 is colon; merfish_2 and merfish_3
are both liver but different sections; merfish_4 is lung, not brain.

Usage
  python line_image.py --f1 "...\benchmark_full_all.xlsx" ^
                       --f2 "...\benchmark_evaluation_20260818_new.xlsx" ^
                       --outdir figs
  python line_image.py ... --list            # tables only, no figures
  python line_image.py ... --rank            # rank-transform the fig2 axes
  python line_image.py ... --keep-variants   # keep StarDist (+15px) separate
"""
import argparse
import os
import re
import warnings

import matplotlib
import numpy as np
import pandas as pd

from workbook_schema import IMAGE_SHEET, SUMMARY_SHEET, canonicalize_columns, resolve_sheet

warnings.filterwarnings("ignore")

# ── palette ──────────────────────────────────────────────────────────
RED_D, RED, RED_L = "#A63A3A", "#D96A6A", "#F2C4C0"
BLU_D, BLU, BLU_L = "#2C5F87", "#5B8DB8", "#C3D9EC"
INK, INK_M, INK_L = "#1A1A1A", "#4D4D4D", "#8C8C8C"

DSC = ["#A63A3A", "#2C5F87", "#D96A6A", "#5B8DB8", "#C05353",
       "#3E729C", "#E28C86", "#7BAACE", "#8B2E2E", "#1F4763",
       "#D98C4A", "#4A9D8E", "#7B5AA6", "#6B8E23", "#B5651D",
       "#5F7A8C", "#C98B8B"]
MEC = ["#A63A3A", "#2C5F87", "#D96A6A", "#5B8DB8", "#C05353",
       "#3E729C", "#E28C86", "#7BAACE", "#8B2E2E", "#1F4763",
       "#D98C4A", "#4A9D8E", "#7B5AA6", "#6B8E23"]
MK = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h", "*", "p", "8"]

MM = 1 / 25.4
W1, W2 = 89 * MM, 183 * MM

FS_AXIS_LABEL = 13
FS_REGIME = 12
FS_TICK = 11
FS_LEGEND = 11
FS_LEGEND_TITLE = 11.5
FS_SUBTITLE = 12
FS_TITLE = 13
FS_CAPTION = 9.5

FRAME_LW = 1.8          # fig1 outer frame
PANEL_LW = 1.0          # fig2 panel box

SUPERVISED = {"ucs", "proseg"}

COLMAP = {
    "gt\u7ec6\u80de\u6570": "gt_cells", "\u9884\u6d4b\u7ec6\u80de\u6570": "pred_cells",
    "\u771f\u5b9e\u7ec6\u80de\u6570": "gt_cells", "\u5339\u914d\u6570": "matched", "matchcount": "matched",
    "dice": "dice", "iou": "iou", "aji": "aji",
    "pixelaccuracy": "pixel_accuracy", "\u50cf\u7d20\u7cbe\u5ea6": "pixel_accuracy", "\u50cf\u7d20\u51c6\u786e\u7387": "pixel_accuracy",
    "boundaryf1": "boundary_f1", "boundaryprecision": "boundary_precision",
    "\u8fb9\u754cf1": "boundary_f1", "\u8fb9\u754cprecision": "boundary_precision",
    "boundaryrecall": "boundary_recall", "\u8fb9\u754crecall": "boundary_recall",
    "f1": "f1", "precision": "precision", "recall": "recall",
    "tp": "tp", "fp": "fp", "fn": "fn",
    "dq": "dq", "sq": "sq", "pq": "pq",
    "over-segmentation(fp)": "over_seg", "under-segmentation(fn)": "under_seg",
    "\u8fc7\u5206\u5272(fp)": "over_seg", "\u6b20\u5206\u5272(fn)": "under_seg",
    "\u8fc7\u5206\u5272": "over_seg", "\u6b20\u5206\u5272": "under_seg",
    "mda(ap0.5:0.95)": "map_50_95", "mda_note": "map_note",
    "\u7ec6\u80de\u6bd4": "cell_ratio", "cell_ratio": "cell_ratio",
}

NUMLIKE = ["gt_cells", "pred_cells", "cell_ratio", "matched", "precision",
           "recall", "f1", "dice", "iou", "aji", "pixel_accuracy",
           "boundary_f1", "boundary_precision", "boundary_recall",
           "tp", "fp", "fn", "dq", "sq", "pq", "over_seg", "under_seg",
           "map_50_95", "loc_mean_um", "loc_median_um", "loc_p95_um",
           "count_pearson", "count_spearman", "count_mae", "count_rmse",
           "vec_cosine", "vec_js_dist", "vec_pearson", "assign_accuracy",
           "median_diameter_um", "coverage_fraction", "qv_min"]

METRIC_CANDS = ["f1", "precision", "recall", "dice", "iou", "aji", "pq",
                "dq", "sq", "pixel_accuracy", "boundary_f1", "cell_ratio",
                "assign_accuracy", "count_pearson", "count_spearman",
                "vec_cosine", "coverage_fraction", "map_50_95"]

PRETTY = {"f1": "F1", "iou": "IoU", "aji": "AJI", "pq": "PQ", "dq": "DQ",
          "sq": "SQ", "dice": "Dice", "precision": "Precision",
          "recall": "Recall", "cell_ratio": "Predicted / GT cell count",
          "assign_accuracy": "Assignment accuracy",
          "count_pearson": "Per-cell count Pearson r",
          "count_spearman": "Per-cell count Spearman r",
          "vec_cosine": "Expression cosine",
          "pixel_accuracy": "Pixel accuracy",
          "boundary_f1": "Boundary F1",
          "coverage_fraction": "Coverage fraction",
          "map_50_95": "mAP 0.5:0.95"}

CANON = {
    "cellsam": "CellSAM", "cellotype": "CelloType", "cellpose": "Cellpose",
    "stardist": "StarDist", "mesmer": "Mesmer", "cellist": "Cellist",
    "baysor": "Baysor", "proseg": "ProSeg", "comseg": "ComSeg",
    "boms": "BOMS", "ucs": "UCS", "genesegnet": "GeneSegNet",
    "bering": "Bering", "bidcell": "BIDCell", "sopa": "Sopa",
}

DSMAP = {
    "xenium1": "Xenium pancreas", "xeniumpancreaticcancer": "Xenium pancreas",
    "xeniumpancreas": "Xenium pancreas", "pancreaticcancer": "Xenium pancreas",
    "xenium2": "Xenium breast", "xeniumbreast": "Xenium breast",
    "xeniumbreastcancer": "Xenium breast", "breast": "Xenium breast",
    "breastcancer": "Xenium breast",
    "xenium3": "Xenium lymph", "xeniumlymph": "Xenium lymph",
    "xeniumlymphnode": "Xenium lymph", "xeniumroicrop": "Xenium lymph",
    "lymph": "Xenium lymph",
    "xenium4": "Xenium liver", "xeniumliver": "Xenium liver",
    "liver": "Xenium liver",
    "xenium5": "Xenium brain", "xeniummousebrain": "Xenium brain",
    "mousebrain": "Xenium brain",
    "xenium6": "Xenium colon", "xeniumcolon": "Xenium colon",
    "colon": "Xenium colon",
    "cosmx1": "CosMx pancreas", "cosmxpancreas": "CosMx pancreas",
    "cosmxpancreaswtx": "CosMx pancreas", "pancreasfull": "CosMx pancreas",
    "pancreas": "CosMx pancreas",
    "cosmx2": "CosMx lymph", "cosmx3": "CosMx lymph",
    "cosmxlymphnode": "CosMx lymph", "cosmx2lymphnode": "CosMx lymph",
    "cosmxlymph": "CosMx lymph", "lymphnode": "CosMx lymph",
    "cosmx2fov48": "CosMx lymph", "cosmx2fov261": "CosMx lymph",
    "stereo1": "Stereo E16.5 S6", "e165e2s6": "Stereo E16.5 S6",
    "stereoe165e2s6": "Stereo E16.5 S6",
    "stereo2": "Stereo E14.5 S3", "e145e1s3": "Stereo E14.5 S3",
    "stereoe145e1s3": "Stereo E14.5 S3",
    "stereo3": "Stereo E16.5 S7", "e165e2s7": "Stereo E16.5 S7",
    "stereoe165e2s7": "Stereo E16.5 S7",
    "stereo4": "Stereo mouse embryo",
    "stereomouseembryo": "Stereo mouse embryo",
    "merfish1": "MERFISH brain", "merfishbrain": "MERFISH brain",
    "merfishbrains1r1": "MERFISH brain",
    "merfish2": "MERFISH liver 1", "merfishliver1": "MERFISH liver 1",
    "merfish3": "MERFISH liver 2", "merfishliver2": "MERFISH liver 2",
    "merfish4": "MERFISH lung", "merfishlung": "MERFISH lung",
    "merfishlungcancer": "MERFISH lung",
}

DS_ORDER = ["Xenium pancreas", "Xenium breast", "Xenium lymph",
            "Xenium liver", "Xenium brain", "Xenium colon",
            "CosMx pancreas", "CosMx lymph",
            "MERFISH brain", "MERFISH liver 1", "MERFISH liver 2",
            "MERFISH lung",
            "Stereo E16.5 S6", "Stereo E14.5 S3", "Stereo E16.5 S7",
            "Stereo mouse embryo"]


def _key(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def canon_method(x, keep_variants=False):
    if not isinstance(x, str):
        return x
    s = x.strip()
    suffix = ""
    m = re.search(r"[\uff08(]\s*\+?\s*(\d+)\s*px\s*[)\uff09]", s, re.I)
    if m:
        if keep_variants:
            suffix = f" (+{m.group(1)}px)"
        s = s[:m.start()]
    return CANON.get(_key(s), s.strip()) + suffix


def canon_dataset(x, extra=None):
    if not isinstance(x, str):
        return x
    k = _key(x)
    if extra and k in extra:
        return extra[k]
    return DSMAP.get(k, x.strip())


def base_method(x):
    return re.sub(r"\s*\(.*\)$", "", str(x)).strip()


def label_of(m):
    return (f"{m} (supervised)"
            if _key(base_method(m)) in SUPERVISED else m)


def nice(c):
    return PRETTY.get(c, c.replace("_", " ").capitalize())


def order_ds(vals):
    v = list(vals)
    return ([x for x in DS_ORDER if x in v] +
            sorted(x for x in v if x not in DS_ORDER))


# ── style ────────────────────────────────────────────────────────────
def set_style(save):
    if save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    fam = next((f for f in ("Arial", "Helvetica", "DejaVu Sans")
                if f in have), "sans-serif")
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [fam],
        "font.size": FS_TICK,
        "axes.labelsize": FS_AXIS_LABEL, "axes.titlesize": FS_SUBTITLE,
        "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
        "legend.fontsize": FS_LEGEND,
        "axes.linewidth": PANEL_LW, "axes.edgecolor": INK,
        "xtick.major.width": 1.0, "ytick.major.width": 1.0,
        "xtick.major.size": 4.0, "ytick.major.size": 4.0,
        "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK,
        "lines.linewidth": 1.2, "legend.frameon": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    print(f"  font: {fam}")
    return plt


def out(fig, outdir, name):
    import matplotlib.pyplot as plt
    if outdir:
        for e in ("pdf", "png"):
            fig.savefig(os.path.join(outdir, f"{name}.{e}"),
                        dpi=600, bbox_inches="tight", pad_inches=.12)
        print(f"  -> {name}.pdf / .png")
        plt.close(fig)
    else:
        plt.show()


# ── data ─────────────────────────────────────────────────────────────
def truthy(s):
    return (s.astype(str).str.strip().str.lower()
            .isin(["true", "1", "yes", "y", "\u662f", "t"]))


def rename_cols(d, tag):
    ren = {}
    for c in d.columns:
        k = str(c).strip().lower().replace(" ", "")
        if k in COLMAP and COLMAP[k] != c:
            ren[c] = COLMAP[k]
    if ren:
        d.rename(columns=ren, inplace=True)
        print(f"  {tag}: renamed {len(ren)} columns")
    return d


def ensure_ratio(d, tag):
    if "cell_ratio" in d.columns and \
            pd.to_numeric(d["cell_ratio"], errors="coerce").notna().sum() >= 4:
        return d
    if "pred_cells" in d.columns and "gt_cells" in d.columns:
        p = pd.to_numeric(d["pred_cells"], errors="coerce")
        g = pd.to_numeric(d["gt_cells"], errors="coerce").replace(0, np.nan)
        d["cell_ratio"] = p / g
        print(f"  {tag}: derived cell_ratio from pred_cells / gt_cells "
              f"({d['cell_ratio'].notna().sum()} values)")
    return d


def dedupe(d, tag):
    if not {"method", "dataset"} <= set(d.columns):
        return d
    n0 = len(d)
    mets = [c for c in METRIC_CANDS if c in d.columns]
    d = d.copy()
    d["_filled"] = d[mets].notna().sum(axis=1) if mets else 0
    d["_t"] = (pd.to_datetime(d["mtime"], errors="coerce")
               if "mtime" in d.columns else pd.NaT)
    dup = d.duplicated(subset=["method", "dataset"], keep=False)
    if dup.any():
        print(f"  {tag}: duplicated (method, dataset) —")
        for (m, s), n in (d.loc[dup, ["method", "dataset"]]
                          .value_counts().items()):
            print(f"      {m:<18} x {s:<22} {n} rows")
    d = (d.sort_values(["_t", "_filled"], ascending=[False, False],
                       na_position="last")
         .drop_duplicates(subset=["method", "dataset"], keep="first"))
    if n0 - len(d):
        print(f"  {tag}: kept {len(d)} of {n0} rows")
    return d.drop(columns=["_filled", "_t"])


def load(f1, f2, s1, s2, extra_ds=None, keep_variants=False):
    print("loading ...")
    with pd.ExcelFile(f1) as workbook:
        rna = workbook.parse(resolve_sheet(workbook, s1))
    with pd.ExcelFile(f2) as workbook:
        img = workbook.parse(resolve_sheet(workbook, s2))
    for d, tag in ((rna, "RNA"), (img, "image")):
        canonicalize_columns(d)
        rename_cols(d, tag)
        for c in NUMLIKE:
            if c not in d.columns:
                continue
            b = d[c].notna().sum()
            d[c] = pd.to_numeric(d[c], errors="coerce")
            lost = b - d[c].notna().sum()
            if lost:
                print(f"  ! {tag}.{c}: {lost} non-numeric -> NaN "
                      f"(column misalignment)")
        if "method" in d.columns:
            raw = sorted(d["method"].dropna().astype(str).unique())
            d["method"] = d["method"].map(
                lambda v: canon_method(v, keep_variants))
            new = sorted(d["method"].dropna().astype(str).unique())
            if len(new) < len(raw):
                print(f"  {tag}: {len(raw)} method names -> {len(new)}")
                for n in new:
                    src = [r for r in raw
                           if canon_method(r, keep_variants) == n]
                    if len(src) > 1:
                        print(f"      {n}  <-  {src}")
        if "dataset" in d.columns:
            raw = sorted(d["dataset"].dropna().astype(str).unique())
            d["dataset"] = d["dataset"].map(
                lambda v: canon_dataset(v, extra_ds))
            miss = [r for r in raw if _key(r) not in DSMAP
                    and not (extra_ds or {}).get(_key(r))]
            if miss:
                print(f"  {tag}: not in the hard-coded map "
                      f"(add with --dsmap raw=canonical): {miss}")
        for col, dv in (("uses_platform_prior", False),
                        ("detection_comparable", True),
                        ("data_error", False)):
            d[col] = truthy(d[col]) if col in d.columns else dv
    rna = ensure_ratio(rna, "RNA")
    img = ensure_ratio(img, "image")
    n0 = len(rna)
    rna = rna[~rna["data_error"]].copy()
    if len(rna) < n0:
        print(f"  dropped {n0 - len(rna)} rows flagged data_error")
    rna = dedupe(rna, "RNA")
    img = dedupe(img, "image")
    print(f"  RNA    {len(rna):3d} rows / {rna['method'].nunique()} methods "
          f"/ {rna['dataset'].nunique()} datasets")
    print(f"  image  {len(img):3d} rows / {img['method'].nunique()} methods "
          f"/ {img['dataset'].nunique()} datasets")
    return rna, img


def show_inventory(d, tag):
    print(f"\n  {tag} inventory")
    print(f"    methods  ({d['method'].nunique()}): "
          f"{sorted(d['method'].dropna().astype(str).unique())}")
    for s in order_ds(d["dataset"].dropna().astype(str).unique()):
        h = d[d["dataset"] == s]
        print(f"      {s:<24} {len(h):>2}   "
              f"{sorted(h['method'].astype(str).unique())}")


def metric_report(d, tag):
    rows = []
    for c in METRIC_CANDS:
        if c not in d.columns:
            continue
        v = pd.to_numeric(d[c], errors="coerce").dropna()
        if len(v) < 4:
            continue
        iqr = float(v.quantile(.75) - v.quantile(.25))
        cv = float(v.std() / max(abs(v.mean()), 1e-9))
        rows.append((c, len(v), float(v.min()), float(v.median()),
                     float(v.max()), iqr, cv))
    if not rows:
        return
    rows.sort(key=lambda r: -r[5])
    print(f"\n  metric spread — {tag}   (larger IQR = more separable)")
    print(f"    {'metric':<20}{'n':>5}{'min':>9}{'median':>9}"
          f"{'max':>9}{'IQR':>9}{'CV':>8}")
    print("    " + "-" * 69)
    for c, n, lo, md, hi, iqr, cv in rows:
        flag = "  <- near-constant" if iqr < .08 else ""
        print(f"    {c:<20}{n:>5}{lo:>9.3f}{md:>9.3f}"
              f"{hi:>9.3f}{iqr:>9.3f}{cv:>8.2f}{flag}")


def pair_check(d, xk, yk, tag):
    if xk not in d.columns or yk not in d.columns:
        print(f"  {tag}: axes {xk} x {yk} — column missing")
        return
    s = d[[xk, yk]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(s) < 5:
        return
    r = s[xk].corr(s[yk], method="spearman")
    msg = f"  {tag}: axes {xk} x {yk}   n = {len(s)}   rho = {r:+.2f}"
    if abs(r) > .85:
        msg += "   <- near-redundant, pick a different pair"
    elif abs(r) < .5:
        msg += "   <- well separated"
    print(msg)


def rank01(v):
    return pd.Series(v).rank(method="average", pct=True).to_numpy()


def colour_maps(*frames):
    ds, me = [], []
    for d in frames:
        if "dataset" in d.columns:
            ds += list(d["dataset"].dropna().astype(str).unique())
        if "method" in d.columns:
            me += list(d["method"].dropna().astype(str).unique())
    ds, me = order_ds(set(ds)), sorted(set(me))
    return ({k: DSC[i % len(DSC)] for i, k in enumerate(ds)}, ds,
            {k: MEC[i % len(MEC)] for i, k in enumerate(me)}, me)


def spread(xs, ys, r=.026, n=40):
    xs = np.asarray(xs, float).copy()
    ys = np.asarray(ys, float).copy()
    for i in range(len(xs)):
        for _ in range(n):
            close = ((np.abs(xs[:i] - xs[i]) < r) &
                     (np.abs(ys[:i] - ys[i]) < r))
            if not close.any():
                break
            k = int(close.sum())
            ang = k * 2.39996
            xs[i] += r * .62 * np.cos(ang)
            ys[i] += r * .62 * np.sin(ang)
    return xs, ys


# ── Fig 1 ────────────────────────────────────────────────────────────
def fig_quadrant(d0, dsc, outdir, plt, name, ycands, subtitle):
    from matplotlib.lines import Line2D

    ycol = next((c for c in ycands if c in d0.columns
                 and d0[c].notna().sum() >= 4), None)
    if ycol is None or "cell_ratio" not in d0.columns \
            or d0["cell_ratio"].notna().sum() < 4:
        print(f"  {name} skipped — need cell_ratio plus one of {ycands}")
        return
    d = d0.dropna(subset=["cell_ratio", ycol]).copy()
    d = d[d["cell_ratio"] > 0]
    if len(d) < 4:
        print(f"  {name} skipped (too few complete rows)")
        return
    d["dataset"] = d["dataset"].astype(str)
    print(f"  {name}: y = {ycol}, {len(d)} points, "
          f"{d['method'].nunique()} methods, {d['dataset'].nunique()} datasets")

    d["rx"] = rank01(d["cell_ratio"]) * 2 - 1
    d["ry"] = rank01(d[ycol]) * 2 - 1
    me_all = sorted(d["method"].dropna().astype(str).unique())
    ds_all = order_ds(d["dataset"].dropna().astype(str).unique())
    mm = {m: MK[i % len(MK)] for i, m in enumerate(me_all)}

    fig, ax = plt.subplots(figsize=(W1 * 3.0, W1 * 2.9))
    LO, HI = -1.0, 1.0
    ax.set_xlim(LO, HI)
    ax.set_ylim(LO, HI)
    # square in figure units, not just in data units: without this the
    # quadrants are equal-area on paper only if the axes box happens to be
    # square, which tight_layout does not guarantee
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(INK)
        s.set_linewidth(FRAME_LW)

    ax.add_patch(plt.Rectangle((LO, 0), 1, 1, facecolor=BLU_L,
                               alpha=.34, lw=0, zorder=0))
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor=RED_L,
                               alpha=.34, lw=0, zorder=0))
    ax.add_patch(plt.Rectangle((LO, LO), 1, 1, facecolor=BLU_L,
                               alpha=.16, lw=0, zorder=0))
    ax.add_patch(plt.Rectangle((0, LO), 1, 1, facecolor=RED_D,
                               alpha=.13, lw=0, zorder=0))

    ar = dict(arrowstyle="-|>", color=INK, lw=1.5, mutation_scale=17,
              shrinkA=0, shrinkB=0)
    ax.annotate("", xy=(HI, 0), xytext=(LO, 0), arrowprops=ar, zorder=2)
    ax.annotate("", xy=(0, HI), xytext=(0, LO), arrowprops=ar, zorder=2)

    xs, ys = spread(d["rx"].values, d["ry"].values, r=.060)
    xs = np.clip(xs, LO + .035, HI - .035)
    ys = np.clip(ys, LO + .035, HI - .035)
    for (_, r), px, py in zip(d.iterrows(), xs, ys):
        ax.scatter(px, py, s=88, marker=mm.get(r["method"], "o"),
                   facecolor=dsc.get(r["dataset"], INK_L),
                   edgecolor="white", linewidth=1.0, alpha=.95, zorder=5)

    reg = dict(fontsize=FS_REGIME, fontweight="bold", color=INK,
               zorder=6, transform=ax.transAxes)
    ax.text(.25, 1.045, "Under-detection", ha="center", va="center", **reg)
    ax.text(.75, 1.045, "Fragmentation", ha="center", va="center", **reg)
    ax.text(-.045, .75, "High quality", ha="center", va="center",
            rotation=90, **reg)
    ax.text(-.045, .25, "Low quality", ha="center", va="center",
            rotation=90, **reg)

    h_ds = [Line2D([], [], marker="o", ls="", ms=9, mfc=dsc[s],
                   mec="white", mew=1.0, label=s) for s in ds_all]
    h_me = [Line2D([], [], marker=mm[m], ls="", ms=9, mfc=INK_L,
                   mec="white", mew=1.0, label=label_of(m)) for m in me_all]
    l1 = ax.legend(handles=h_ds, title="Dataset", loc="upper left",
                   bbox_to_anchor=(1.03, 1.0), handletextpad=.7,
                   labelspacing=.42, borderpad=.3,
                   title_fontproperties={"size": FS_LEGEND_TITLE,
                                         "weight": "bold"})
    ax.add_artist(l1)
    ax.legend(handles=h_me, title="Method", loc="upper left",
              bbox_to_anchor=(1.03, 1.0 - .058 * (len(ds_all) + 2.0)),
              handletextpad=.7, labelspacing=.42, borderpad=.3,
              title_fontproperties={"size": FS_LEGEND_TITLE,
                                    "weight": "bold"})

    mx = float(np.median(d["cell_ratio"]))
    my = float(np.median(d[ycol]))
    fig.text(.44, -.045,
             f"{subtitle}.  Axes rank-transformed and rescaled to [-1, 1]; "
             f"the cross sits at the median\n"
             f"({nice('cell_ratio')} = {mx:.2f}, {nice(ycol)} = {my:.2f}).",
             ha="center", fontsize=FS_CAPTION, color=INK_M)
    out(fig, outdir, name)


# ── Fig 2 ────────────────────────────────────────────────────────────
def iso_f1(ax, c, lim):
    """F1 = 2PR/(P+R) = c  =>  P = cR / (2R - c), valid for R > c/2."""
    r = np.linspace(c / 2 + 1e-3, 1, 400)
    p = c * r / (2 * r - c)
    m = ((p > lim[0]) & (p <= min(1.0, lim[1])) &
         (r >= lim[0]) & (r <= lim[1]))
    if m.sum() < 5:
        return
    ax.plot(r[m], p[m], ls=(0, (2.5, 2.0)), color=INK_L, lw=.7,
            alpha=.8, zorder=1)


def by_dataset(d, ttl, accent, mec, outdir, plt, name,
               xk, yk, rank=False, ncol=6, iso=False, diag=True):
    from matplotlib.lines import Line2D
    if xk not in d.columns or yk not in d.columns:
        have = [c for c in METRIC_CANDS if c in d.columns]
        print(f"  {name} skipped (need {xk} + {yk}; available: {have})")
        return
    s = d.dropna(subset=[xk, yk]).copy()
    if len(s) < 2:
        print(f"  {name} skipped (too few complete rows)")
        return
    s["dataset"] = s["dataset"].astype(str)

    if rank:
        s["_x"], s["_y"] = rank01(s[xk]), rank01(s[yk])
        xlab = f"{nice(xk)}  (rank)"
        ylab = f"{nice(yk)}  (rank)"
        lim = (-.05, 1.05)
        iso = False
    else:
        s["_x"] = s[xk].astype(float)
        s["_y"] = s[yk].astype(float)
        xlab, ylab = nice(xk), nice(yk)
        lo = float(min(s["_x"].min(), s["_y"].min()))
        hi = float(max(s["_x"].max(), s["_y"].max()))
        pad = max(.05, (hi - lo) * .09)
        lim = (lo - pad, hi + pad)

    ds_all = order_ds(s["dataset"].unique())
    me_all = sorted(s["method"].dropna().astype(str).unique())
    print(f"  {name}: {len(s)} points, {len(ds_all)} datasets, "
          f"{len(me_all)} methods, axes = {xk} x {yk}"
          + ("  [rank]" if rank else "") + ("  [iso-F1]" if iso else "")
          + ("" if diag else "  [no diagonal]"))

    ncol = min(ncol, len(ds_all))
    nrow = int(np.ceil(len(ds_all) / ncol))
    side = 2.55
    fig, axes = plt.subplots(nrow, ncol, squeeze=False,
                             figsize=(ncol * side + 1.0, nrow * side + 2.0))
    jit = (lim[1] - lim[0]) * .030

    for i, ds in enumerate(ds_all):
        ax = axes[i // ncol][i % ncol]
        g = s[s["dataset"] == ds]
        ax.set_facecolor("white")
        if iso:
            for c in (.2, .4, .6, .8):
                iso_f1(ax, c, lim)
        if diag:
            ax.plot(lim, lim, ls=(0, (3, 2.5)), color=INK_L, lw=.7,
                    alpha=.9, zorder=2)

        xs, ys = spread(g["_x"].values, g["_y"].values, r=jit)
        for (_, r), qx, qy in zip(g.iterrows(), xs, ys):
            ax.scatter(qx, qy, s=95, marker="o",
                       facecolor=mec.get(r["method"], INK_L),
                       edgecolor="white", linewidth=1.0, alpha=.95, zorder=4)

        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal", adjustable="box")
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(INK)
            sp.set_linewidth(PANEL_LW)
        ax.tick_params(which="both", labelbottom=False, labelleft=False,
                       top=False, right=False, direction="out", length=4,
                       width=1.0, color=INK)
        ax.set_title(f"{ds}   (n = {len(g)})", fontsize=FS_SUBTITLE - 1,
                     fontweight="bold", color=INK, pad=6)
        if (i + ncol) >= len(ds_all):
            ax.set_xlabel(xlab, fontsize=FS_AXIS_LABEL - 3)
        if i % ncol == 0:
            ax.set_ylabel(ylab, fontsize=FS_AXIS_LABEL - 3)

    for j in range(len(ds_all), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")

    h = [Line2D([], [], marker="o", ls="", ms=10, mfc=mec[m],
                mec="white", mew=1.0, label=label_of(m)) for m in me_all]
    nc = min(len(me_all), 7)
    fig.legend(handles=h, title="Method", loc="lower center",
               bbox_to_anchor=(.5, -.045), ncol=nc, handletextpad=.6,
               columnspacing=1.6, borderpad=.4,
               title_fontproperties={"size": FS_LEGEND_TITLE,
                                     "weight": "bold"})
    fig.suptitle(ttl, fontsize=FS_TITLE, fontweight="bold", color=accent,
                 y=1.005)
    fig.tight_layout(rect=(0, .035, 1, .985))
    out(fig, outdir, name)


# ── main ─────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--f1", required=True)
    ap.add_argument("--f2", required=True)
    ap.add_argument("--sheet1", default=SUMMARY_SHEET)
    ap.add_argument("--sheet2", default=IMAGE_SHEET)
    ap.add_argument("--outdir", default="")
    ap.add_argument("--x-rna", default="assign_accuracy")
    ap.add_argument("--y-rna", default="count_pearson")
    ap.add_argument("--x-img", default="recall")
    ap.add_argument("--y-img", default="precision")
    ap.add_argument("--rank", action="store_true")
    ap.add_argument("--ncol", type=int, default=6)
    ap.add_argument("--keep-variants", action="store_true")
    ap.add_argument("--dsmap", default="")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if a.outdir:
        os.makedirs(a.outdir, exist_ok=True)
    extra = {}
    for kv in a.dsmap.split(","):
        if "=" in kv:
            k, v = kv.split("=", 1)
            extra[_key(k)] = v.strip()

    plt = set_style(bool(a.outdir))
    rna, img = load(a.f1, a.f2, a.sheet1, a.sheet2, extra, a.keep_variants)
    show_inventory(rna, "transcript-based")
    show_inventory(img, "image-based")
    metric_report(rna, "transcript-based")
    metric_report(img, "image-based")
    print()
    pair_check(rna, a.x_rna, a.y_rna, "transcript-based")
    pair_check(img, a.x_img, a.y_img, "image-based")
    if a.list:
        return
    print()

    dsc, ds_all, mec, me_all = colour_maps(rna, img)
    fig_quadrant(rna, dsc, a.outdir, plt, "fig1a_quadrants_transcript",
                 ["assign_accuracy", "count_pearson", "vec_cosine", "f1"],
                 "Transcript-based methods")
    fig_quadrant(img, dsc, a.outdir, plt, "fig1b_quadrants_image",
                 ["dice", "iou", "aji", "pq", "f1"],
                 "Image-based methods")
    iso_rna = {a.x_rna, a.y_rna} == {"recall", "precision"}
    iso_img = {a.x_img, a.y_img} == {"recall", "precision"}
    by_dataset(rna, "Transcript-based methods", RED_D, mec, a.outdir, plt,
               "fig2a_transcript_by_dataset", a.x_rna, a.y_rna,
               a.rank, a.ncol, iso_rna, diag=True)
    by_dataset(img, "Image-based methods", BLU_D, mec, a.outdir, plt,
               "fig2b_image_by_dataset", a.x_img, a.y_img,
               a.rank, a.ncol, iso_img, diag=False)
    print("\ndone.")


if __name__ == "__main__":
    main()
