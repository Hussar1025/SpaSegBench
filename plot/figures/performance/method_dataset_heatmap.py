#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Method-by-dataset heatmap of composite ranks from two workbooks
==========================================================
Rows represent all methods.
Columns represent unique base dataset IDs across both workbooks.
Each cell summarizes a method's overall performance on one dataset.

Dataset grouping
  * Variants such as xenium_1_rep2 and xenium_1 with other suffixes share the base ID xenium_1.
    Rows with the same base ID in both workbooks contribute to the same heatmap column.
    The score for that column can use metrics from both workbooks.
  * Average duplicate rows for each method and base dataset within a workbook.

Composite score calculation
  1. Join both workbooks by method and base dataset ID so each pair can use metrics from either source.
     Tag metric names internally by source so metrics sharing a name remain distinct.
  2. Rank methods for each metric within each dataset. Rank 1 is best.
     Rank large values first for higher-is-better metrics and small values first for error and count metrics.
     Rank cell count ratios by proximity to 1 and average ties.
  3. Compute a weighted mean of the metric ranks for each method and dataset.
     Lower composite scores indicate better performance.
         score(method, dataset) = sum(weight(metric) * rank(method, dataset, metric))
     Give less weight to metrics that are strongly correlated with many others.
     This reduces the influence of groups of related metrics such as Dice, IoU, PQ, and F1.
     Compute one Spearman correlation matrix over all merged metrics.
  4. Draw a heatmap with better (lower) scores in red and higher scores in blue.

The default input workbooks are these Desktop files. Use --xlsx to override them.
    benchmark_result_image.xlsx
    benchmark_result_omics.xlsx

Example commands
    python method_dataset_heatmap.py
    python method_dataset_heatmap.py --weight equal
    python method_dataset_heatmap.py --add-counts --colorbar
    python method_dataset_heatmap.py --xlsx a.xlsx,b.xlsx --sources image,omics
"""
from __future__ import annotations
import argparse
import os
import re
import sys
from functools import reduce as freduce
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

from workbook_schema import IMAGE_SHEET, canonical_column, canonicalize_columns, resolve_sheet

# ============================================================
# 0. Input defaults and tags for metrics with the same name in different workbooks
# ============================================================
DEFAULT_XLSX_LIST = [
    os.path.join(os.path.expanduser("~"), "Desktop", "benchmark_result_image.xlsx"),
    os.path.join(os.path.expanduser("~"), "Desktop", "benchmark_result_omics.xlsx"),
]
DEFAULT_SOURCES = ["image", "omics"]
DEFAULT_OUTDIR = os.path.dirname(DEFAULT_XLSX_LIST[0])
DEFAULT_SHEET = IMAGE_SHEET

QUALITY_METRICS = [
    "Dice", "IoU", "Pixel Accuracy", "AJI", "PQ", "DQ", "SQ",
    "F1", "Precision", "Recall",
    "Boundary F1", "Boundary Precision", "Boundary Recall",
    "mDA(AP0.5:0.95)",
]
COUNT_METRICS = ["over-segmentation (FP)", "under-segmentation (FN)", "TP", "FP", "FN"]
LOWER_IS_BETTER = set(COUNT_METRICS)
NEUTRAL = {"cell_ratio"}
LOWER_KEYWORDS = ["error", "rmse", "mae", "mse", "loss", "\u8bef\u5dee",
                  "distance", "dist", "diff", "hausdorff", "hd95", "hd", "\u8ddd\u79bb",
                  "over-segmentation", "under-segmentation", "false positive", "false negative", "missed detection",
                  "\u8fc7\u5206\u5272", "\u6b20\u5206\u5272", "\u5047\u9633", "\u5047\u9634", "\u6f0f\u68c0"]
# Flag higher-is-better metrics whose names suggest an error, distance, or spread.
SUSPICIOUS_KEYWORDS = ["um", "µm", "dist", "diff", "p95", "p99", "std", "var",
                       "error", "loss", "mae", "rmse", "hd", "\u8bef\u5dee", "\u8ddd\u79bb"]
NON_METRIC_COLS = {"method", "dataset", "reference", "mDA_note",
                   "gt_cells", "pred_cells",
                   "ds_base", "platform", "ds_label", "cell_ratio", "__source__"}
METHOD_CANON = {
    "cellpose": "Cellpose", "stardist": "StarDist", "cellsam": "CellSAM",
    "mesmer": "Mesmer", "cellotype": "CelloType", "celltype": "CelloType",
}
METHOD_ORDER = ["Cellpose", "StarDist", "CellSAM", "Mesmer", "CelloType"]
PLATFORM_ORDER = ["xenium", "merfish", "cosmx", "stereo"]

# ============================================================
# 1. Font selection
# ============================================================
def setup_font(user_font: str | None = None) -> str:
    prefer = [user_font] if user_font else []
    prefer += ["Microsoft YaHei", "SimHei", "PingFang SC", "Heiti SC",
               "Source Han Sans SC", "Noto Sans CJK SC", "WenQuanYi Zen Hei",
               "Arial Unicode MS", "DejaVu Sans"]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((f for f in prefer if f and f in installed), "DejaVu Sans")
    plt.rcParams["font.sans-serif"] = [chosen] + [f for f in prefer if f and f in installed]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False
    return chosen

# ============================================================
# 2. Read data and normalize names
# ============================================================
def pick_sheet(xls: pd.ExcelFile, want: str) -> str:
    want = resolve_sheet(xls, want)
    if want in xls.sheet_names:
        return want
    print(f"[Info] Sheet {want!r} was unavailable. Using {xls.sheet_names[0]!r}.")
    return xls.sheet_names[0]

def load_sheet(xlsx: str, want: str) -> pd.DataFrame:
    with pd.ExcelFile(xlsx) as xls:
        df = xls.parse(pick_sheet(xls, want))
    return canonicalize_columns(df)

def canon_method(m: str) -> str:
    s = str(m).strip()
    mm = re.match(r"^([A-Za-z]+)(.*)$", s)
    if not mm:
        return s
    stem, rest = mm.group(1), mm.group(2)
    return (METHOD_CANON.get(stem.lower(), stem) + rest).strip()

def dataset_base(name: str) -> str:
    """Map variants such as xenium_1_rep2 to the base dataset ID xenium_1."""
    s = str(name).strip()
    m = re.match(r"^([a-zA-Z]+_\d+)", s)          # Standard platform_number ID.
    if m:
        return m.group(1)
    m2 = re.match(r"^([A-Za-z]+)[\s_\-]*\d+", s)   # Accept alternate separators.
    if m2:
        return m2.group(0)
    return s

def platform_of(base: str) -> str:
    return base.split("_")[0].lower()

def method_sort_key(name: str):
    stem = re.match(r"^([A-Za-z]+)", str(name))
    base = stem.group(1) if stem else str(name)
    canon = METHOD_CANON.get(base.lower(), base)
    idx = METHOD_ORDER.index(canon) if canon in METHOD_ORDER else len(METHOD_ORDER)
    return (idx, str(name))

def ds_sort_key(base: str):
    plat = platform_of(base)
    pi = PLATFORM_ORDER.index(plat) if plat in PLATFORM_ORDER else len(PLATFORM_ORDER)
    m = re.search(r"_(\d+)", base)
    return (pi, plat, int(m.group(1)) if m else 99, base)

# ============================================================
# 3. Clean rows. Duplicate measurements are averaged later.
# ============================================================
def tidy(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for need in ("method", "dataset"):
        if need not in df.columns:
            raise SystemExit(f"[Error] Missing column {need!r}. Available columns: {list(df.columns)}")
    df["method"] = df["method"].map(canon_method)
    df["ds_base"] = df["dataset"].map(dataset_base)
    df["platform"] = df["ds_base"].map(platform_of)

    var_label: dict[str, str] = {}
    for raw in df["dataset"].astype(str):
        b = dataset_base(raw)
        # Display the base ID for all variants of the same dataset.
        var_label[b] = b
    df["ds_label"] = df["ds_base"].map(lambda b: var_label.get(b, b))

    gt = pd.to_numeric(df["gt_cells"], errors="coerce") if "gt_cells" in df else pd.Series(np.nan, index=df.index)
    pred = pd.to_numeric(df["pred_cells"], errors="coerce") if "pred_cells" in df else pd.Series(np.nan, index=df.index)
    df["cell_ratio"] = pred / gt.replace(0, np.nan)

    for c in QUALITY_METRICS + COUNT_METRICS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

# ============================================================
# 4. Detect metrics and rank direction
# ============================================================
def looks_lower(metric: str) -> bool:
    m = str(metric).lower()
    if any(k in m for k in LOWER_KEYWORDS):
        return True
    if "loc" in m and ("um" in m or "µm" in m):     # Lower localization error is better.
        return True
    return False

def _numeric_frac(s: pd.Series) -> float:
    """Return the fraction of nonempty cells that can be parsed as numbers."""
    raw = int(s.notna().sum())
    if raw == 0:
        return 0.0
    return int(pd.to_numeric(s, errors="coerce").notna().sum()) / raw

def detect_metrics(df: pd.DataFrame, args) -> tuple[list[str], dict[str, str]]:
    exclude = {canonical_column(x) for x in args.exclude.split(",")} if getattr(args, "exclude", None) else set()
    if args.metrics:
        want = [canonical_column(m) for m in args.metrics.split(",")]
        metrics = [m for m in want if m in df.columns]
        miss = [m for m in want if m not in df.columns]
        if miss:
            print(f"[Info] Ignoring unavailable metrics: {miss}")
    else:
        known_q = [m for m in QUALITY_METRICS if m in df.columns]
        known_c = [m for m in COUNT_METRICS if m in df.columns]
        name_bad = ("file", "path", "xlsx", "xls", "csv", "source", "\u6587\u4ef6", "\u8def\u5f84", "\u6765\u6e90",
                    "note", "comment", "url", "dir", "\u5907\u6ce8", "\u8bf4\u660e")
        others = []
        for c in df.columns:
            if c in NON_METRIC_COLS or c in known_q or c in known_c:
                continue
            lc = str(c).lower()
            if any(t in lc for t in name_bad):        # Skip file, path, and note columns.
                continue
            if _numeric_frac(df[c]) >= args.numeric_frac:
                others.append(c)
        metrics = list(known_q)
        if args.add_cell_ratio and "cell_ratio" in df.columns:
            metrics.append("cell_ratio")
        metrics += others
        if args.add_counts:
            metrics += known_c
    if exclude:
        dropped = [m for m in metrics if m in exclude]
        if dropped:
            print(f"[Info] Excluded metrics: {dropped}")
        metrics = [m for m in metrics if m not in exclude]
    metrics = [m for m in metrics if pd.to_numeric(df[m], errors="coerce").notna().any()]

    extra_lower = {canonical_column(x) for x in args.lower_better.split(",")} if args.lower_better else set()
    extra_higher = {canonical_column(x) for x in args.higher_better.split(",")} if args.higher_better else set()
    directions = {}
    for m in metrics:
        if m in extra_lower:
            directions[m] = "lower"
        elif m in extra_higher:
            directions[m] = "higher"
        elif m in NEUTRAL:
            directions[m] = "neutral"
        elif m in LOWER_IS_BETTER or m in COUNT_METRICS:
            directions[m] = "lower"
        elif looks_lower(m):
            directions[m] = "lower"
        else:
            directions[m] = "higher"
    return metrics, directions

# ============================================================
# 5. Average repeated measurements by method and base dataset, then tag metrics by source
# ============================================================
def reduce_workbook(xlsx: str, source: str, args, label_map: dict[str, str]):
    df = tidy(load_sheet(xlsx, args.sheet))
    if args.methods:
        df = df[df["method"].isin({canon_method(m.strip()) for m in args.methods.split(",")})]
    if args.datasets:
        df = df[df["ds_base"].isin({d.strip() for d in args.datasets.split(",")})]
    if df.empty:
        print(f"[Skip] No rows remain after filtering {source}.")
        return None, [], {}, {}

    metrics, directions = detect_metrics(df, args)
    if not metrics:
        print(f"[Skip] No usable metrics in {source}.")
        return None, [], {}, {}

    print(f"Detected metrics ({len(metrics)}):")
    for m in metrics:
        tag = "higher is better" if directions[m] == "higher" else "lower is better" if directions[m] == "lower" else "closer to 1 is better"
        print(f"  - {m}  [{tag}]")

    # Flag metrics whose names suggest an error or distance but currently rank higher values first.
    suspect = [m for m in metrics if directions[m] == "higher"
               and any(k in str(m).lower() for k in SUSPICIOUS_KEYWORDS)]
    if suspect:
        print("  [Warning] Check the direction of these higher-is-better metrics. Their names suggest lower or neutral scores:")
        for m in suspect:
            print(f"       {m}")
        print(f'     To rank lower values first, use --lower-better "{",".join(suspect)}"')

    for b in df["ds_base"]:
        label_map.setdefault(b, b)

    # Treat text in metric columns as missing values.
    for m in metrics:
        df[m] = pd.to_numeric(df[m], errors="coerce")

    # Average multiple rows for the same method and base dataset.
    aggd = {m: "mean" for m in metrics}
    part = df.groupby(["method", "ds_base"], as_index=False).agg(aggd)

    # Use source tags internally to keep metrics with the same name distinct.
    ren = {m: f"{m}·{source}" for m in metrics}
    part = part.rename(columns=ren)
    dirs = {ren[m]: directions[m] for m in metrics}
    src_of = {ren[m]: source for m in metrics}
    return part, list(ren.values()), dirs, src_of

# ============================================================
# 6. Correlation-adjusted weights
# ============================================================
def metric_spearman_corr(df: pd.DataFrame, metrics: list[str], directions: dict[str, str]) -> pd.DataFrame:
    X = df[metrics].apply(pd.to_numeric, errors="coerce").copy()
    for m in metrics:
        if directions[m] == "lower":
            X[m] = -X[m]
        elif directions[m] == "neutral":
            X[m] = -(X[m] - 1.0).abs()
    return X.corr(method="spearman")

def corr_redundancy_weights(R: pd.DataFrame) -> pd.Series:
    absR = R.abs().fillna(0.0)
    redundancy = absR.sum(axis=1).replace(0, np.nan)     # Includes self-correlation.
    w = 1.0 / redundancy
    return (w / w.sum()).fillna(0.0)

# ============================================================
# 7. Rank each metric within each dataset and compute composite scores
# ============================================================
def per_dataset_rank(df: pd.DataFrame, metric: str, direction: str) -> pd.Series:
    vals = pd.to_numeric(df[metric], errors="coerce")
    if direction == "neutral":
        key, asc = (vals - 1.0).abs(), True
    elif direction == "lower":
        key, asc = vals, True
    else:
        key, asc = vals, False
    return key.groupby(df["ds_base"]).rank(ascending=asc, method="average")

def composite_scores(df: pd.DataFrame, metrics: list[str], directions: dict[str, str],
                     weights: pd.Series) -> pd.DataFrame:
    R = pd.DataFrame(index=df.index)
    for m in metrics:
        R[m] = per_dataset_rank(df, m, directions[m]).values
    w = weights.reindex(metrics).fillna(0.0).to_numpy(dtype=float)
    vals = R.to_numpy(dtype=float)
    scores = np.full(len(df), np.nan)
    for i in range(len(df)):
        row = vals[i]
        mask = ~np.isnan(row)
        if not mask.any():
            continue
        ww, rr = w[mask], row[mask]
        scores[i] = float(np.average(rr, weights=ww)) if ww.sum() > 0 else float(rr.mean())
    out = df[["method", "ds_base", "ds_label"]].copy()
    out["score"] = scores
    return out

# ============================================================
# 8. Draw the heatmap with one column per dataset
# ============================================================
def make_cmap(name: str | None):
    if name:
        return plt.get_cmap(name)
    return LinearSegmentedColormap.from_list(
        "light_rb", ["#a7c7e0", "#cfe0ee", "#f2f1ee", "#f6ded9", "#e8a6a6"])

def draw(mat: pd.DataFrame, args, title: str) -> plt.Figure:
    methods = list(mat.index)
    cols = list(mat.columns)
    M = mat.to_numpy(dtype=float)
    masked = np.ma.masked_invalid(M)
    finite = np.isfinite(M)
    vmin = float(np.nanmin(M)) if finite.any() else 1.0
    vmax = float(np.nanmax(M)) if finite.any() else 2.0
    if vmax <= vmin:
        vmax = vmin + 1.0

    base_cmap = make_cmap(args.cmap) if args.cmap is None else plt.get_cmap(args.cmap)
    cmap = base_cmap.reversed().copy()        # Red denotes better (lower) ranks.
    cmap.set_bad(color="#e6e6e6")
    norm = Normalize(vmin=vmin, vmax=vmax)

    fig_w = max(args.fig_w, 3.4 + args.cell_w * len(cols))
    fig_h = max(args.fig_h, 1.6 + args.cell_h * len(methods))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=args.dpi)
    ax.imshow(masked, cmap=cmap, norm=norm, aspect="auto",
              interpolation="nearest", origin="upper")

    ax.set_xticks(np.arange(len(cols) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(methods) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=0)

    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=42, ha="left", fontsize=args.col_fs)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")

    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, fontsize=args.row_fs)
    for s in ax.spines.values():
        s.set_visible(False)

    if args.annot:
        for i in range(len(methods)):
            for j in range(len(cols)):
                v = M[i, j]
                if np.isnan(v):
                    continue
                ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                        fontsize=args.annot_fs, color="#242424")

    if args.colorbar:
        cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                          fraction=0.018, pad=0.01)
        cb.set_label("Composite score (weighted mean rank, red indicates better)", fontsize=9)
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0, labelsize=8)

    if title:
        ax.set_title(title, fontsize=11, pad=26)
    fig.tight_layout()
    return fig

# ============================================================
# 9. main
# ============================================================
def main(argv=None):
    p = argparse.ArgumentParser(
        description="Combine two workbooks into a method-by-dataset heatmap of composite ranks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--xlsx", default=",".join(DEFAULT_XLSX_LIST),
                   help="Comma-separated workbook paths")
    p.add_argument("--sources", default=",".join(DEFAULT_SOURCES),
                   help="Comma-separated source tags, one per workbook.")
    p.add_argument("--sheet", default=DEFAULT_SHEET, help="Worksheet name. Falls back to the first sheet if unavailable.")
    p.add_argument("--outdir", default=DEFAULT_OUTDIR)
    p.add_argument("--prefix", default="fig2_dataset_score")
    p.add_argument("--metrics", default=None, help="Comma-separated metrics. Defaults to automatic detection.")
    p.add_argument("--add-counts", action="store_true", help="Include count metrics in the composite score.")
    p.add_argument("--add-cell-ratio", action="store_true", help="Include the cell count ratio in the composite score.")
    p.add_argument("--lower-better", default=None, help="Comma-separated metrics for which lower values are better.")
    p.add_argument("--higher-better", default=None, help="Comma-separated metrics for which higher values are better.")
    p.add_argument("--numeric-frac", type=float, default=0.5,
                   help="Minimum fraction of nonempty cells that must be numeric for automatic metric detection.")
    p.add_argument("--exclude", default=None,
                   help="Comma-separated columns to skip, such as median_diameter_um or uses_platform_prior.")
    p.add_argument("--weight", default="corr", choices=["corr", "equal"],
                   help="Composite weights: corr adjusts for correlation, and equal weights metrics equally.")
    p.add_argument("--method-order", default="score", choices=["score", "name", "input"],
                   help="Row order: score ranks by overall mean, name uses the configured method order, and input preserves input order.")
    p.add_argument("--methods", default=None, help="Comma-separated methods to include.")
    p.add_argument("--datasets", default=None, help="Comma-separated base dataset IDs to include.")
    p.add_argument("--cmap", default=None, help="Override the colormap before reversal.")
    p.add_argument("--no-annot", dest="annot", action="store_false")
    p.add_argument("--colorbar", action="store_true")
    p.add_argument("--title", default="Method by dataset composite score (mean rank)")
    p.add_argument("--cell-w", type=float, default=0.72)
    p.add_argument("--cell-h", type=float, default=0.44)
    p.add_argument("--annot-fs", type=float, default=7.6)
    p.add_argument("--row-fs", type=float, default=9.5)
    p.add_argument("--col-fs", type=float, default=9.0)
    p.add_argument("--fig-w", type=float, default=8.5)
    p.add_argument("--fig-h", type=float, default=4.5)
    p.add_argument("--dpi", type=int, default=220)
    p.add_argument("--font", default=None)
    p.add_argument("--no-pdf", dest="save_pdf", action="store_false")
    p.set_defaults(annot=True, save_pdf=True)
    args = p.parse_args(argv)

    paths = [x.strip() for x in args.xlsx.split(",") if x.strip()]
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    if len(sources) != len(paths):
        sources = [os.path.splitext(os.path.basename(x))[0] for x in paths]
        print(f"[Info] Source tags do not match the number of workbooks. Using filenames: {sources}")
    missing = [x for x in paths if not os.path.exists(x)]
    if missing:
        raise SystemExit("[Error] Files not found:\n  " + "\n  ".join(missing))
    os.makedirs(args.outdir, exist_ok=True)
    font_used = setup_font(args.font)

    # Average repeated measurements and tag metrics in each workbook.
    label_map: dict[str, str] = {}
    parts, all_metrics, all_dirs, metric_src = [], [], {}, {}
    for xlsx, src in zip(paths, sources):
        print(f"\n================  {src}:{os.path.basename(xlsx)}  ================")
        part, mets, dirs, srcof = reduce_workbook(xlsx, src, args, label_map)
        if part is None:
            continue
        parts.append(part)
        all_metrics += mets
        all_dirs.update(dirs)
        metric_src.update(srcof)

    if not parts:
        raise SystemExit("[Error] No usable data in the input workbooks.")

    # Outer-join all measurements by method and base dataset ID.
    merged = freduce(lambda l, r: pd.merge(l, r, on=["method", "ds_base"], how="outer"), parts)
    merged["ds_label"] = merged["ds_base"].map(lambda b: label_map.get(b, b))

    # Report the number of metrics each source contributes per dataset.
    print("\n[Merged dataset coverage by metric source]")
    for b in sorted(merged["ds_base"].unique(), key=ds_sort_key):
        sub = merged[merged["ds_base"] == b]
        counts = {}
        for m in all_metrics:
            if m in sub and pd.to_numeric(sub[m], errors="coerce").notna().any():
                counts[metric_src[m]] = counts.get(metric_src[m], 0) + 1
        detail = ", ".join(f"{s}:{n}" for s, n in counts.items()) or "none"
        print(f"  {b:>14} ← {detail}")

    # Calculate correlation-adjusted weights once across all merged metrics.
    if args.weight == "corr":
        R = metric_spearman_corr(merged, all_metrics, all_dirs)
        weights = corr_redundancy_weights(R)
        print("\n[Spearman metric correlation matrix (image and omics)]"); print(R.round(2).to_string())
        print("\n[Correlation-adjusted weights]"); print(weights.round(3).to_string())
    else:
        weights = pd.Series(1.0, index=all_metrics)

    # Pivot composite scores into a method-by-dataset matrix.
    scores = composite_scores(merged, all_metrics, all_dirs, weights)
    methods_sorted = sorted(scores["method"].unique(), key=method_sort_key)
    bases_sorted = sorted(scores["ds_base"].unique(), key=ds_sort_key)
    mat = scores.pivot_table(index="method", columns="ds_base", values="score", aggfunc="mean")
    mat = mat.reindex(index=methods_sorted, columns=bases_sorted)
    mat.columns = [label_map.get(b, b) for b in mat.columns]     # Display base dataset IDs.

    if args.method_order == "score":
        order = mat.mean(axis=1, skipna=True).sort_values(ascending=True, na_position="last").index
        mat = mat.loc[order]
    elif args.method_order == "name":
        mat = mat.loc[sorted(mat.index, key=method_sort_key)]

    fig = draw(mat, args, args.title)
    base = os.path.join(args.outdir, args.prefix)
    outs = []
    png = base + ".png"; fig.savefig(png, dpi=args.dpi, bbox_inches="tight", facecolor="white"); outs.append(png)
    if args.save_pdf:
        pdf = base + ".pdf"; fig.savefig(pdf, bbox_inches="tight", facecolor="white"); outs.append(pdf)
    plt.close(fig)
    csv = base + "_data.csv"; mat.to_csv(csv, encoding="utf-8-sig"); outs.append(csv)

    print(f"\nFont: {font_used}")
    print(f"Rows (methods): {mat.shape[0]}   Columns (datasets): {mat.shape[1]}   Sources: {sources}")
    print("Each cell shows the correlation-weighted mean metric rank for that method and dataset. Lower scores are better.")
    print("Output files:")
    for o in outs:
        print("  " + o)

if __name__ == "__main__":
    sys.exit(main())
