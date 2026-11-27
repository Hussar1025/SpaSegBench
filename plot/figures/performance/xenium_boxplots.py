# -*- coding: utf-8 -*-
"""
Figs. 3c and 3d — Xenium boxplots by method and metric (16 methods)
======================================================================

Each box shows one method's distribution across the 10 Xenium datasets. The label n counts the datasets represented.
Transcript-level and image-based methods are plotted separately, with five representative metrics per group.
  Transcript-level methods (Fig. 3c) use one metric from each capability group.
      Detection F1, median localization error, count Pearson r, expression cosine similarity, and assignment accuracy.
  Image-based methods (Fig. 3d) use one metric from each metric group.
      Instance detection F1 (equivalent to DQ), Dice, Boundary F1, segmentation quality (SQ), and panoptic quality (PQ).

Data and display conventions
  * Covers nine transcript-level methods and seven image-based methods, including Baysor, Bering, DISSECT, Cellpose-3, and UNSEG.
    Cellpose is labeled Cellpose-SAM.
  * DATASET_ALIAS maps alternate Xenium names, such as xenium7 and xenium_breast, to xenium_1 through xenium_10.
    This preserves datasets whose names in the image workbook lack the "xenium_" prefix.
  * The omics workbook uses the same cleaning rules as the main analysis, including column alignment and filtering d40 tuning rows and incompatible ROIs.
  * Rows labeled xenium_liver with about 10,654 ground-truth cells are reassigned to the CosMx human brain dataset.
  * Filled circles mark standard panels (xenium_1/2/4/6/8). Open circles mark Xenium Prime 5K panels (xenium_3/5/7/9/10).
    A filled diamond marks xenium_1, the whole-slide dataset with H&E input.
    The legend below each plot identifies these dataset types.
Box styles, colors, typography, ordering, and sample counts are shared across the plots.
"""

import os
import re
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from workbook_schema import IMAGE_SHEET, canonicalize_columns, resolve_sheet

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica", "Liberation Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


# ==========================================================================
# Input workbooks and output directory
# ==========================================================================
DESKTOP = os.path.join(os.path.expanduser("~"), "Desktop")
PATH_OMICS = os.path.join(DESKTOP, "benchmark_result_omics.xlsx")
PATH_IMAGE = os.path.join(DESKTOP, "benchmark_result_image.xlsx")
OUT_DIR = os.path.join(DESKTOP, "boxplots")

FILE_FORMAT = "pdf"
MULTIPAGE_PDF = False

PLATFORMS = ["xenium"]          # Fig. 3 covers the 10 Xenium datasets.
EXPECT_N_DATASETS = 10

METRICS_OMICS = ["f1", "loc_median_um", "count_pearson", "vec_cosine", "assign_accuracy"]
METRICS_IMAGE = ["F1", "Dice", "Boundary F1", "SQ", "PQ"]

SOURCES = {
    "omics": dict(path=PATH_OMICS, sheet=None, metrics=METRICS_OMICS, gt_col="gt_cells",
                  zero_is_missing=["loc_mean_um", "loc_median_um", "loc_p95_um"],
                  check_f1=True, clean=True),
    "image": dict(path=PATH_IMAGE, sheet=IMAGE_SHEET, metrics=METRICS_IMAGE, gt_col="gt_cells",
                  zero_is_missing=[], check_f1=False, clean=False),
}

METRIC_INFO = {
    "f1": ("F1", "high"), "precision": ("Precision", "high"), "recall": ("Recall", "high"),
    "cell_ratio": ("Cell count ratio", "target1"),
    "loc_median_um": ("Median loc. error (um)", "low"), "loc_p95_um": ("P95 loc. error (um)", "low"),
    "count_pearson": ("Count Pearson r", "high"), "count_mae": ("Count MAE", "low"),
    "vec_cosine": ("Expression cosine", "high"), "assign_accuracy": ("Assignment accuracy", "high"),
    "Dice": ("Dice", "high"), "IoU": ("IoU", "high"), "Pixel Accuracy": ("Pixel accuracy", "high"),
    "AJI": ("AJI", "high"), "Boundary F1": ("Boundary F1", "high"), "SQ": ("SQ", "high"),
    "DQ": ("DQ", "high"), "PQ": ("PQ", "high"), "F1": ("F1", "high"),
    "Precision": ("Precision", "high"), "Recall": ("Recall", "high"),
}
ARROW = {"high": "(higher is better)", "low": "(lower is better)", "target1": "(closer to 1 is better)"}


# ==========================================================================
# Plot appearance
# ==========================================================================
TICK_FS, ROW_FS, TITLE_FS, N_FS = 13, 15, 14, 11
PLOT_W_IN = 3.0
LEFT_IN = 2.6
RIGHT_IN, TOP_IN, BOTTOM_IN = 0.30, 0.52, 0.82
ROW_H_IN = 0.52
BOX_WIDTH = 0.55
N_XTICKS = 4
SORT_MODE = "alpha"
ALPHA_CASE_INSENSITIVE = True
FRAME_COLOR = "#1A1A1A"
FRAME_WIDTH = 0.8
MIN_BOX_N = 4
SHOW_POINTS = True
SHOW_N = True

# Marker shapes distinguish panel size and whole-slide input.
STD_PANEL = {"xenium_1", "xenium_2", "xenium_4", "xenium_6", "xenium_8"}     # About 540 genes.
PANEL_5K = {"xenium_3", "xenium_5", "xenium_7", "xenium_9", "xenium_10"}     # Xenium Prime 5K
WHOLE_SLIDE = {"xenium_1"}                                                   # Whole-slide H&E input.
SHOW_MARKER_LEGEND = True

# Use the same method colors across figures.
METHOD_COLORS = {
    # Transcript-level methods
    "ProSeg": "#2E7CF6", "UCS": "#F2994A", "Cellist": "#27AE60", "BOMS": "#9B51E0",
    "ComSeg": "#EB5757", "GeneSegNet": "#00B8D9", "Baysor": "#D4AF37", "Bering": "#6B7280",
    "DISSECT": "#A0522D",
    # Image-based methods
    "Cellpose-SAM": "#2E7CF6", "Cellpose-3": "#56CCF2", "StarDist": "#F2994A",
    "CellSAM": "#27AE60", "Mesmer": "#9B51E0", "CelloType": "#EB5757", "UNSEG": "#6B7280",
}
FALLBACK_COLOR = "#8C8C8C"

DISPLAY_NAMES = {
    "proseg": "ProSeg", "ucs": "UCS", "boms": "BOMS", "baysor": "Baysor",
    "bering": "Bering", "cellist": "Cellist", "comseg": "ComSeg",
    "genesegnet": "GeneSegNet", "dissect": "DISSECT",
    "cellpose": "Cellpose-SAM", "cellpose-sam": "Cellpose-SAM", "cellpose3": "Cellpose-3",
    "cellpose-3": "Cellpose-3", "stardist": "StarDist", "cellsam": "CellSAM",
    "mesmer": "Mesmer", "cellotype": "CelloType", "unseg": "UNSEG",
}

# Map alternate dataset names to their benchmark IDs.
DATASET_ALIAS = {
    "cosmx_2_lymph_node": "cosmx_2", "cosmx_lymph_node": "cosmx_2", "cosmx_human_brain": "cosmx_3",
    "merfish_mouse_brain": "merfish_1", "merfish_liver1": "merfish_2", "merfish_liver2": "merfish_3",
    "merfish_lung_cancer": "merfish_4", "merfish_breast_cancer": "merfish_breast",
    "merfish_uterine": "merfish_uterian", "stereo_mouse_embryo_center3000": "stereo_4",
    "xenium7": "xenium_7", "xenium9": "xenium_9", "xenium10": "xenium_10",
    "xenium_pancreas_cancer": "xenium_1", "xenium_breast": "xenium_2", "xenium_roi_crop": "xenium_3",
    "xenium_liver": "xenium_4", "xenium_mouse_brain": "xenium_5", "xenium_colon": "xenium_6",
}
LIVER_FIX_GT, LIVER_FIX_TOL, LIVER_FIX_TO = 10654, 50, "cosmx_human_brain"
NONCOMP_PAT = (r"ROI subset|GT scope differs|ROI 6000px|cell count scope differs"
               r"|ROI\u5b50\u96c6|GT \u53e3\u5f84\u4e0d\u540c|\u7ec6\u80de\u6570\u53e3\u5f84\u6709\u522b")
GT_TOL = 0.10


# ==========================================================================
# Data preparation
# ==========================================================================
def normalize_method(name):
    base = re.sub(r"\s*[\uff08(].*?[)\uff09]\s*$", "", str(name)).strip()
    return DISPLAY_NAMES.get(base.lower(), base)


def normalize_dataset(name):
    s = re.sub(r"^(new|original|\u65b0|\u539f)[_\-]?", "", str(name).strip(), flags=re.IGNORECASE)
    s = s.split()[0].lower()
    return DATASET_ALIAS.get(s, s)


def clean_omics(df, gt_col):
    """Apply the omics workbook cleaning used for the main analysis."""
    upp = df["uses_platform_prior"].astype(str).str.strip() if "uses_platform_prior" in df.columns \
        else pd.Series("", index=df.index)
    tune = upp.str.contains("d40", na=False)
    df, upp = df[~tune].copy(), upp[~tune]
    shifted = pd.to_numeric(upp, errors="coerce").notna() & ~upp.isin(["True", "False"])
    if shifted.any() and "median_diameter_um" in df.columns:
        df["assign_accuracy"] = pd.to_numeric(df["assign_accuracy"], errors="coerce")
        df.loc[shifted, "assign_accuracy"] = pd.to_numeric(df.loc[shifted, "median_diameter_um"], errors="coerce")
    gt = pd.to_numeric(df[gt_col], errors="coerce")
    mode = gt.groupby(df["ds"]).transform(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
    bad = (gt / mode - 1).abs() > GT_TOL
    if "note" in df.columns:
        bad |= df["note"].astype(str).str.contains(NONCOMP_PAT, regex=True)
    print(f"  [Clean] Removed {int(tune.sum())} d40 tuning rows, corrected {int(shifted.sum())} misaligned rows, "
          f"and excluded {int(bad.sum())} ROI subsets with different ground-truth scope.")
    return df[~bad]


def load(src):
    with pd.ExcelFile(src["path"]) as xl:
        sheet = resolve_sheet(xl, src["sheet"]) if src["sheet"] else xl.sheet_names[0]
        df = canonicalize_columns(xl.parse(sheet))
    df = df[df["method"].notna() & df["dataset"].notna()].copy()

    df["method"] = df["method"].map(normalize_method)
    raw = df["dataset"].astype(str).str.strip().str.split().str[0].str.lower()
    gtv = pd.to_numeric(df[src["gt_col"]], errors="coerce")
    fix = (raw == "xenium_liver") & ((gtv - LIVER_FIX_GT).abs() <= LIVER_FIX_TOL)
    df.loc[fix, "dataset"] = LIVER_FIX_TO
    df["ds"] = df["dataset"].map(normalize_dataset)
    df["platform"] = df["ds"].str.split("_").str[0]
    if src["clean"]:
        df = clean_omics(df, src["gt_col"])

    for col in src["zero_is_missing"]:
        if col in df.columns:
            df.loc[df[col] == 0, col] = np.nan
    if src["check_f1"] and {"f1", "precision", "recall"} <= set(df.columns):
        bad = (df["f1"] == 0) & (df["precision"] > 0) & (df["recall"] > 0)
        df.loc[bad, "f1"] = np.nan

    for c in df.columns:
        if c not in ("method", "dataset", "ds", "platform", "reference",
                     "source", "note", "mDA_note", "uses_platform_prior"):
            df[c] = pd.to_numeric(df[c], errors="coerce")

    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    agg = df.groupby(["platform", "ds", "method"], as_index=False)[num].mean()
    if src["sheet"] == IMAGE_SHEET and "cell_ratio" not in agg.columns and {"pred_cells", "gt_cells"} <= set(agg.columns):
        agg["cell_ratio"] = agg["pred_cells"] / agg["gt_cells"].replace(0, np.nan)
    return agg.replace([np.inf, -np.inf], np.nan), sheet


# ==========================================================================
# Plotting
# ==========================================================================
def draw_box(sub, metric, platform):
    groups, dsets = {}, {}
    for m, g in sub.groupby("method"):
        g = g.dropna(subset=[metric])
        if len(g):
            groups[m] = g[metric].to_numpy()
            dsets[m] = g["ds"].to_numpy()
    if not groups:
        print(f"    [skip] {metric}: no data")
        return None

    label, direction = METRIC_INFO.get(metric, (metric, "high"))
    if SORT_MODE == "alpha":
        order = sorted(groups, key=(str.lower if ALPHA_CASE_INSENSITIVE else str))
    else:
        if direction == "target1":
            key = lambda m: -abs(np.median(groups[m]) - 1.0)
        elif direction == "low":
            key = lambda m: -np.median(groups[m])
        else:
            key = lambda m: np.median(groups[m])
        order = sorted(groups, key=key, reverse=True)
    n_row = len(order)

    fig_w = LEFT_IN + PLOT_W_IN + RIGHT_IN
    fig_h = BOTTOM_IN + n_row * ROW_H_IN + TOP_IN
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=200)
    ax = fig.add_axes([LEFT_IN / fig_w, BOTTOM_IN / fig_h,
                       PLOT_W_IN / fig_w, n_row * ROW_H_IN / fig_h])

    rng = np.random.default_rng(0)
    for i, m in enumerate(order):
        y = n_row - i
        vals = groups[m]
        color = METHOD_COLORS.get(m, FALLBACK_COLOR)
        if len(vals) >= MIN_BOX_N:
            bp = ax.boxplot(
                [vals], positions=[y], vert=False, widths=BOX_WIDTH,
                patch_artist=True, showfliers=False,
                medianprops=dict(color="#1A1A1A", linewidth=1.6),
                whiskerprops=dict(color="#5A5A5A", linewidth=1.0),
                capprops=dict(color="#5A5A5A", linewidth=1.0),
                boxprops=dict(edgecolor="#1A1A1A", linewidth=0.9),
            )
            bp["boxes"][0].set_facecolor(color)
            bp["boxes"][0].set_alpha(0.65)
        else:
            ax.plot([np.median(vals)] * 2, [y - BOX_WIDTH / 2, y + BOX_WIDTH / 2],
                    color="#1A1A1A", linewidth=1.6, zorder=3)
        if SHOW_POINTS:
            jitter = rng.uniform(-BOX_WIDTH * 0.28, BOX_WIDTH * 0.28, len(vals))
            ys = np.full(len(vals), y) + jitter
            dd = dsets[m]
            for sel, kw in (
                (np.isin(dd, list(WHOLE_SLIDE)),
                 dict(marker="D", s=22, color=color, edgecolors="#1A1A1A", linewidths=0.6)),
                (np.isin(dd, list(PANEL_5K)),
                 dict(marker="o", s=18, facecolors="white", edgecolors=color, linewidths=1.2)),
                (~np.isin(dd, list(WHOLE_SLIDE | PANEL_5K)),
                 dict(marker="o", s=16, color=color, edgecolors="#1A1A1A", linewidths=0.5)),
            ):
                if sel.any():
                    ax.scatter(vals[sel], ys[sel], alpha=0.95, zorder=4, **kw)

    ax.set_ylim(0.4, n_row + 0.6)
    ax.set_yticks(range(1, n_row + 1))
    ax.set_yticklabels(order[::-1], fontsize=ROW_FS)
    ax.tick_params(axis="x", labelsize=TICK_FS, length=3.5, width=FRAME_WIDTH,
                   direction="out", color=FRAME_COLOR)
    ax.tick_params(axis="y", length=3.5, width=FRAME_WIDTH,
                   direction="out", color=FRAME_COLOR)
    ax.locator_params(axis="x", nbins=N_XTICKS)
    ax.grid(True, axis="x", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(FRAME_COLOR)
        ax.spines[side].set_linewidth(FRAME_WIDTH)

    ax.set_xlabel(f"{label}\n{ARROW[direction]}", fontsize=TICK_FS)
    if SHOW_N:
        for i, m in enumerate(order):
            ax.annotate(f"n={len(groups[m])}", xy=(1.025, n_row - i),
                        xycoords=("axes fraction", "data"),
                        va="center", ha="left", fontsize=N_FS, color="#6B7280")
    fig.text(LEFT_IN / fig_w - 0.01, 1 - 0.06 / fig_h,
             f"{platform} platform  (n = datasets)",
             ha="left", va="top", fontsize=TITLE_FS, color="#1A1A1A")
    if SHOW_MARKER_LEGEND:
        from matplotlib.lines import Line2D
        h = [Line2D([], [], ls="", marker="o", ms=5, mfc="#8C8C8C", mec="#1A1A1A", label="Standard panel"),
             Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec="#5A5A5A", mew=1.2, label="Prime 5K"),
             Line2D([], [], ls="", marker="D", ms=5, mfc="#8C8C8C", mec="#1A1A1A", label="Whole slide (H&E)")]
        fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.02, 0.0), ncol=3,
                   frameon=False, fontsize=N_FS, handletextpad=0.2, columnspacing=0.8)
    return fig


def main():
    outdir = OUT_DIR
    if len(sys.argv) == 4:
        SOURCES["omics"]["path"], SOURCES["image"]["path"], outdir = sys.argv[1:4]
    os.makedirs(outdir, exist_ok=True)

    n_fig = 0
    for key, src in SOURCES.items():
        agg, sheet = load(src)
        print(f"\n===== {key} | sheet: {sheet} =====")
        for plat in PLATFORMS:
            sub = agg[agg["platform"] == plat]
            if sub.empty:
                print(f"  [Skip] {plat}: no rows for this platform")
                continue
            dss = sorted(sub["ds"].unique(), key=lambda s: int(s.split("_")[1]) if s.split("_")[1].isdigit() else 99)
            print(f"  {plat}: {len(dss)} datasets {dss}, {sub['method'].nunique()} methods")
            if len(dss) != EXPECT_N_DATASETS:
                print(f"  [Warning] Expected {EXPECT_N_DATASETS} Xenium datasets, found {len(dss)}. Check dataset names.")
            print("  Datasets per method: " + ", ".join(f"{m}={n}" for m, n in
                                              sub.groupby('method')['ds'].nunique().items()))

            metrics = [m for m in src["metrics"] if m in sub.columns]
            for m in set(src["metrics"]) - set(metrics):
                print(f"    [Skip] Missing column {m}")

            if MULTIPAGE_PDF and FILE_FORMAT == "pdf":
                out = os.path.join(outdir, f"box_{key}_{plat}.pdf")
                with PdfPages(out) as pdf:
                    for metric in metrics:
                        fig = draw_box(sub, metric, plat)
                        if fig is None:
                            continue
                        pdf.savefig(fig, bbox_inches="tight", facecolor="white")
                        plt.close(fig)
                        n_fig += 1
                print(f"    -> {out}")
            else:
                for metric in metrics:
                    fig = draw_box(sub, metric, plat)
                    if fig is None:
                        continue
                    safe = re.sub(r"[^0-9A-Za-z]+", "_", metric).strip("_")
                    out = os.path.join(outdir, f"box_{key}_{plat}_{safe}.{FILE_FORMAT}")
                    fig.savefig(out, bbox_inches="tight", facecolor="white")
                    plt.close(fig)
                    n_fig += 1

    print(f"\nSaved {n_fig} {FILE_FORMAT.upper()} figures to {outdir}.")


if __name__ == "__main__":
    main()
