#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Method-by-metric heatmap of ground-truth-weighted mean ranks, one plot per workbook
==========================================================
Rows represent methods.
Columns represent metrics in each workbook.
Each cell shows the ground-truth-weighted mean rank for one method and metric.

Rank calculation
  1. Rank the methods for each dataset and metric independently.
     Higher-is-better metrics rank the largest value first.
     Lower-is-better metrics, including count and error metrics, rank the smallest value first.
     Cell count ratios are ranked by proximity to 1.
     Ties receive the mean rank.
  2. Average each method's ranks across datasets, weighting by ground-truth cell counts.
     Mean rank = sum(rank * ground-truth cell count) / sum(ground-truth cell count).
     Use an unweighted mean if ground-truth cell counts are unavailable.
  3. Draw a method-by-metric heatmap. Lower ranks are redder and higher ranks are bluer.
     The rightmost column combines metric ranks using correlation-adjusted weights by default.

The two workbooks are processed separately. The defaults are these Desktop files.
    benchmark_result_image.xlsx
    benchmark_result_omics.xlsx

Example commands
    python method_metric_heatmap.py
    python method_metric_heatmap.py --add-counts --colorbar
    python method_metric_heatmap.py --summary equal
    python method_metric_heatmap.py --xlsx a.xlsx,b.xlsx
"""
from __future__ import annotations
import argparse
import os
import re
import sys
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
# 0. Input and output defaults
# ============================================================
DEFAULT_XLSX_LIST = [
    os.path.join(os.path.expanduser("~"), "Desktop", "benchmark_result_image.xlsx"),
    os.path.join(os.path.expanduser("~"), "Desktop", "benchmark_result_omics.xlsx"),
]
DEFAULT_OUTDIR = os.path.dirname(DEFAULT_XLSX_LIST[0])
DEFAULT_SHEET = IMAGE_SHEET

# Show known quality metrics first and append other numeric metrics.
QUALITY_METRICS = [
    "Dice", "IoU", "Pixel Accuracy", "AJI", "PQ", "DQ", "SQ",
    "F1", "Precision", "Recall",
    "Boundary F1", "Boundary Precision", "Boundary Recall",
    "mDA(AP0.5:0.95)",
]
COUNT_METRICS = ["over-segmentation (FP)", "under-segmentation (FN)", "TP", "FP", "FN"]
LOWER_IS_BETTER = set(COUNT_METRICS)
NEUTRAL = {"cell_ratio"}
# These keywords identify lower-is-better metrics unless the CLI overrides the direction.
LOWER_KEYWORDS = ["error", "rmse", "mae", "mse", "loss", "\u8bef\u5dee",
                  "distance", "hausdorff", "hd95", "hd", "\u8ddd\u79bb",
                  "over-segmentation", "under-segmentation", "false positive", "false negative", "missed detection",
                  "\u8fc7\u5206\u5272", "\u6b20\u5206\u5272", "\u5047\u9633", "\u5047\u9634", "\u6f0f\u68c0"]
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
    m = re.match(r"^([a-zA-Z]+_\d+)", str(name).strip())
    return m.group(1) if m else str(name).strip()

def platform_of(base: str) -> str:
    return base.split("_")[0].lower()

def method_sort_key(name: str):
    stem = re.match(r"^([A-Za-z]+)", str(name))
    base = stem.group(1) if stem else str(name)
    canon = METHOD_CANON.get(base.lower(), base)
    idx = METHOD_ORDER.index(canon) if canon in METHOD_ORDER else len(METHOD_ORDER)
    return (idx, str(name))

# ============================================================
# 3. Clean and deduplicate to one row per method and dataset
# ============================================================
def tidy(df: pd.DataFrame, dedup: str) -> pd.DataFrame:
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
        if len(raw.strip()) > len(var_label.get(b, "")):
            var_label[b] = raw.strip()
    df["ds_label"] = df["ds_base"].map(lambda b: var_label.get(b, b))

    gt = pd.to_numeric(df["gt_cells"], errors="coerce") if "gt_cells" in df else pd.Series(np.nan, index=df.index)
    pred = pd.to_numeric(df["pred_cells"], errors="coerce") if "pred_cells" in df else pd.Series(np.nan, index=df.index)
    df["gt_cells"] = gt
    df["cell_ratio"] = pred / gt.replace(0, np.nan)

    # Convert known metrics to numeric values.
    for c in QUALITY_METRICS + COUNT_METRICS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if dedup != "none":
        num_cols = [c for c in df.columns if c not in NON_METRIC_COLS | {"method", "dataset"}]
        df["__nc__"] = df[num_cols].apply(lambda s: pd.to_numeric(s, errors="coerce")).notna().sum(axis=1)
        df = (df.sort_values("__nc__", ascending=False)
                .drop_duplicates(["method", "ds_base"], keep="first")
                .drop(columns="__nc__"))
    return df

# ============================================================
# 4. Detect metrics and rank direction
# ============================================================
def looks_lower(metric: str) -> bool:
    m = str(metric).lower()
    return any(k in m for k in LOWER_KEYWORDS)

def detect_metrics(df: pd.DataFrame, args) -> tuple[list[str], dict[str, str]]:
    if args.metrics:
        want = [canonical_column(m) for m in args.metrics.split(",")]
        metrics = [m for m in want if m in df.columns]
        miss = [m for m in want if m not in df.columns]
        if miss:
            print(f"[Info] Ignoring unavailable metrics: {miss}")
    else:
        known_q = [m for m in QUALITY_METRICS if m in df.columns]
        known_c = [m for m in COUNT_METRICS if m in df.columns]
        others = []
        for c in df.columns:
            if c in NON_METRIC_COLS or c in known_q or c in known_c:
                continue
            if pd.to_numeric(df[c], errors="coerce").notna().any():
                others.append(c)          # Include additional numeric metrics, such as omics-specific measures.
        metrics = list(known_q)
        if args.add_cell_ratio and "cell_ratio" in df.columns:
            metrics.append("cell_ratio")
        metrics += others
        if args.add_counts:
            metrics += known_c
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
# 5. Rank per dataset and metric, then compute weighted mean ranks per method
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

def aggregate_ranks(df: pd.DataFrame, metrics: list[str], directions: dict[str, str], weighted: bool) -> pd.DataFrame:
    methods = sorted(df["method"].unique(), key=method_sort_key)
    out = pd.DataFrame(index=methods, columns=metrics, dtype=float)
    gt = pd.to_numeric(df["gt_cells"], errors="coerce")
    gt_all_nan = bool(gt.isna().all())
    if weighted and gt_all_nan:
        print("[Info] Ground-truth cell counts are unavailable. Using unweighted mean ranks.")
    for m in metrics:
        r = per_dataset_rank(df, m, directions[m])
        d = pd.DataFrame({"m": df["method"].values, "r": r.values, "w": gt.values})
        d = d[d["r"].notna()]
        if d.empty:
            continue
        if weighted and not gt_all_nan:
            def _wavg(sub: pd.DataFrame) -> float:
                w = sub["w"].fillna(0.0).to_numpy(dtype=float)
                rr = sub["r"].to_numpy(dtype=float)
                return float(np.average(rr, weights=w)) if w.sum() > 0 else float(rr.mean())
            s = d.groupby("m")[["r", "w"]].apply(_wavg)
        else:
            s = d.groupby("m")["r"].mean()
        out[m] = s
    return out

# ============================================================
# 6. Composite scores and correlation-adjusted weights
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

def composite_column(mat: pd.DataFrame, weights: pd.Series | None) -> pd.Series:
    metrics = list(mat.columns)
    w = pd.Series(1.0, index=metrics) if weights is None else weights.reindex(metrics).fillna(0.0)
    comp = {}
    for method, row in mat.iterrows():
        valid = row.dropna()
        if valid.empty:
            comp[method] = np.nan
            continue
        ww = w.reindex(valid.index).to_numpy(dtype=float)
        rr = valid.to_numpy(dtype=float)
        comp[method] = float(np.average(rr, weights=ww)) if ww.sum() > 0 else float(rr.mean())
    return pd.Series(comp)

# ============================================================
# 7. Draw the heatmap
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
    for t, c in zip(ax.get_xticklabels(), cols):
        if str(c).startswith("Composite"):
            t.set_color("#7a4a4a"); t.set_fontweight("bold")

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
        cb.set_label("Mean rank (lower is better, red indicates better)", fontsize=9)
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0, labelsize=8)

    if title:
        ax.set_title(title, fontsize=11, pad=26)
    fig.tight_layout()
    return fig

# ============================================================
# 8. Process one workbook and draw one heatmap
# ============================================================
def process_one(xlsx: str, args, font_used: str):
    stem = os.path.splitext(os.path.basename(xlsx))[0]
    print(f"\n================  Processing {stem}  ================")
    df = tidy(load_sheet(xlsx, args.sheet), args.dedup)
    if args.methods:
        df = df[df["method"].isin({canon_method(m.strip()) for m in args.methods.split(",")})]
    if args.datasets:
        df = df[df["ds_base"].isin({d.strip() for d in args.datasets.split(",")})]
    if df.empty:
        print(f"[Skip] No rows remain after filtering {stem}.")
        return []

    metrics, directions = detect_metrics(df, args)
    if not metrics:
        print(f"[Skip] No usable metrics in {stem}.")
        return []
    print(f"Detected metrics ({len(metrics)}):")
    for m in metrics:
        print(f"  - {m}  [{ 'higher is better' if directions[m]=='higher' else 'lower is better' if directions[m]=='lower' else 'closer to 1 is better'}]")

    mat = aggregate_ranks(df, metrics, directions, weighted=True)

    comp_label = None
    if args.summary != "none":
        if args.summary == "corr":
            R = metric_spearman_corr(df, metrics, directions)
            w = corr_redundancy_weights(R)
            print("\n[Spearman metric correlation matrix]"); print(R.round(2).to_string())
            print("\n[Correlation-adjusted weights]"); print(w.round(3).to_string())
            comp = composite_column(mat, w); comp_label = "Composite (correlation-weighted)"
        else:
            comp = composite_column(mat, None); comp_label = "Composite (mean rank)"
        mat[comp_label] = comp

    if args.method_order == "score" and comp_label is not None:
        mat = mat.loc[mat[comp_label].sort_values(ascending=True, na_position="last").index]
    elif args.method_order == "name":
        mat = mat.loc[sorted(mat.index, key=method_sort_key)]

    title = f"{args.title}:{stem}"
    fig = draw(mat, args, title)
    base = os.path.join(args.outdir, f"{args.prefix}_{stem}")
    outs = []
    png = base + ".png"; fig.savefig(png, dpi=args.dpi, bbox_inches="tight", facecolor="white"); outs.append(png)
    if args.save_pdf:
        pdf = base + ".pdf"; fig.savefig(pdf, bbox_inches="tight", facecolor="white"); outs.append(pdf)
    plt.close(fig)
    csv = base + "_data.csv"; mat.to_csv(csv, encoding="utf-8-sig"); outs.append(csv)
    print(f"Rows (methods): {mat.shape[0]}   Columns: {mat.shape[1]}")
    return outs

# ============================================================
# 9. main
# ============================================================
def main(argv=None):
    p = argparse.ArgumentParser(
        description="Draw one heatmap of ground-truth-weighted mean ranks per workbook.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--xlsx", default=",".join(DEFAULT_XLSX_LIST),
                   help="Comma-separated workbook paths")
    p.add_argument("--sheet", default=DEFAULT_SHEET, help="Worksheet name. Falls back to the first sheet if unavailable.")
    p.add_argument("--outdir", default=DEFAULT_OUTDIR)
    p.add_argument("--prefix", default="fig1_metricrank")
    p.add_argument("--metrics", default=None, help="Comma-separated metrics. Defaults to automatic detection.")
    p.add_argument("--add-counts", action="store_true", help="Include count metrics such as TP, FP, FN, over- and under-segmentation.")
    p.add_argument("--add-cell-ratio", action="store_true", help="Include the cell count ratio, ranked by proximity to 1.")
    p.add_argument("--lower-better", default=None, help="Comma-separated metrics for which lower values are better.")
    p.add_argument("--higher-better", default=None, help="Comma-separated metrics for which higher values are better.")
    p.add_argument("--summary", default="corr", choices=["none", "equal", "corr"],
                   help="Composite column weights: none omits it, equal weights metrics equally, corr adjusts for correlation.")
    p.add_argument("--method-order", default="score", choices=["score", "name", "input"])
    p.add_argument("--dedup", default="complete", choices=["complete", "none"])
    p.add_argument("--methods", default=None, help="Comma-separated methods to include.")
    p.add_argument("--datasets", default=None, help="Comma-separated base dataset IDs to include.")
    p.add_argument("--cmap", default=None, help="Override the colormap before reversal.")
    p.add_argument("--no-annot", dest="annot", action="store_false")
    p.add_argument("--colorbar", action="store_true")
    p.add_argument("--title", default="Method rankings (ground-truth-weighted mean rank)")
    p.add_argument("--cell-w", type=float, default=0.86)
    p.add_argument("--cell-h", type=float, default=0.42)
    p.add_argument("--annot-fs", type=float, default=8.0)
    p.add_argument("--row-fs", type=float, default=9.5)
    p.add_argument("--col-fs", type=float, default=9.5)
    p.add_argument("--fig-w", type=float, default=9.0)
    p.add_argument("--fig-h", type=float, default=4.5)
    p.add_argument("--dpi", type=int, default=220)
    p.add_argument("--font", default=None)
    p.add_argument("--no-pdf", dest="save_pdf", action="store_false")
    p.set_defaults(annot=True, save_pdf=True)
    args = p.parse_args(argv)

    paths = [x.strip() for x in args.xlsx.split(",") if x.strip()]
    missing = [x for x in paths if not os.path.exists(x)]
    if missing:
        raise SystemExit("[Error] Files not found:\n  " + "\n  ".join(missing))
    os.makedirs(args.outdir, exist_ok=True)
    font_used = setup_font(args.font)

    all_outs = []
    for x in paths:
        all_outs += process_one(x, args, font_used)

    print(f"\nFont: {font_used}")
    print("Each cell is the ground-truth-weighted mean rank across datasets. Rank 1 is best.")
    print("Output files:")
    for o in all_outs:
        print("  " + o)

if __name__ == "__main__":
    sys.exit(main())
