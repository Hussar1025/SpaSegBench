# -*- coding: utf-8 -*-
"""
Weighted-rank bubble matrices for transcript-level and image-based methods

Each marker represents a method's weighted mean rank for one metric across datasets.
  * Rank methods within each dataset. Rank 1 is best. Ties receive the mean rank.
  * Weight each dataset by its ground-truth cell count.
  * Normalize the weighted mean rank to a score from 0 to 1, where 1 is best.

Marker encodings make the figure readable in grayscale.
  Area increases with the score.
  Shape becomes squarer as the score increases. The superellipse exponent is set
  so the area relative to its bounding square changes linearly.
  Color ranges from light blue (low) through light gray to light red (high).
Metric rows alternate between gray and white backgrounds.

Each panel selects and ranks six metrics independently. Scores are comparable within a panel.
  Panel 1 has row labels on the left and a legend on the right.
  Panel 2 has row labels on the right and a legend on the left.
Method names are merged case-insensitively and sorted alphabetically.

Specify metrics explicitly or use "auto" to select them with pick_metrics().
  Automatic selection prefers metrics reported for all methods and skips candidates
  with absolute Spearman correlation above 0.97 against an already selected metric.

Layout and metric selection
  1. Anchor top tick labels directly above the center of each method column.
     rotation=32 + ha="left" + rotation_mode="anchor"
     This keeps rotated labels aligned with the columns.
  2. Exclude headers with a standalone "gt" token from automatic metric selection,
     including gt, n_gt, gt_coverage, and mean_gt_area.
     The gt_cells column still supplies dataset weights.

Usage
  1. Set the workbook paths and worksheet names in PANELS.
  2. python viz_rank_matrix.py
"""

import os
import re
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # Remove this line to use an interactive backend.
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from scipy.optimize import brentq
from scipy.special import gamma

from workbook_schema import IMAGE_SHEET, SUMMARY_SHEET, canonicalize_columns, resolve_sheet

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════════
DESKTOP = os.path.join(os.path.expanduser("~"), "Desktop")
OUT_DIR = os.path.join(DESKTOP, "rank_matrices")

# Panel 1: transcript-level methods with an explicit metric list.
METRICS_TX = [
    dict(key="F1",        label="F1",                        higher=True,
         cols=["f1", "f1_score"]),
    dict(key="Precision", label="Precision",                 higher=True,
         cols=["precision"]),
    dict(key="Loc",       label="Localization\n(median μm)", higher=False,
         cols=["loc_median_um", "loc_mean_um"]),
    dict(key="Count",     label="Count\n(Pearson r)",        higher=True,
         cols=["count_pearson", "count_spearman"]),
    dict(key="Vector",    label="Expression\n(cosine)",      higher=True,
         cols=["vec_cosine", "vec_pearson"]),
    dict(key="Assign",    label="Assignment\n(accuracy)",    higher=True,
         cols=["assign_accuracy", "assignment_accuracy"]),
]

PANELS = [
    dict(name="Transcript-level methods",
         path=os.path.join(DESKTOP, "benchmark_full_omics.xlsx"),
         sheet=SUMMARY_SHEET,
         metrics=METRICS_TX,
         ylabel_side="left",
         out="rank_matrix_transcript",
         title="Transcript-level methods"),
    dict(name="Image-based methods",
         path=os.path.join(DESKTOP, "benchmark_result_image.xlsx"),
         # The first worksheet may contain transcript-level results.
         # Select the separate image segmentation summary.
         sheet=IMAGE_SHEET,
         metrics="auto",              # Select six metrics based on coverage.
         ylabel_side="right",
         out="rank_matrix_image",
         title="Image-based methods"),
]

N_AUTO = 6                  # Number of automatically selected metrics.
REDUNDANT_R = 0.97          # Skip columns highly correlated with metrics already selected.
AUTO_MIN_METHOD_COVER = 1.0  # Fraction of methods that must report the metric.
AUTO_MIN_CELL_COVER = 0.85   # Minimum nonmissing fraction across method and dataset pairs.

# Match normalized column names in this order during automatic metric selection.
AUTO_PREFER = [
    "f1", "precision", "recall", "dice", "iou", "mean_iou", "jaccard",
    "pq", "sq", "aji", "nsd", "boundary_f1", "ap", "ap50",
    "cell_ratio", "loc_median_um", "count_pearson", "vec_cosine",
    "assign_accuracy",
]

# Match normalized column names for metrics where smaller values are better.
LOWER_IS_BETTER = re.compile(
    r"(dist|_err|error|mae|rmse|_js_|jsd|loss|_um$|hausdorff|deviation)")

# Columns excluded from metric selection.
EXCLUDE_COL = re.compile(
    r"^(gt_cells|pred_cells|matched|n_|qv_min|roi|mtime|source|note|"
    r"index|unnamed|.*_n$|overlap_n|.*_rows$|coverage_fraction|"
    r"uses_platform_prior|.*_independent|detection_comparable)")

# Exclude any column with a standalone "gt" token.
# Examples include gt, gt_cells, n_gt, gt_coverage, mean_gt_area, and gt_area_um.
# The pattern respects token boundaries.
EXCLUDE_GT = re.compile(r"(^|_)gt(_|$)")

# A panel with sheet=None uses these hints to find a summary worksheet.
SUMMARY_HINT = ["summary", "all", "overview", "\u6c47\u603b", "\u603b\u8868"]

NORMALIZE_DATASET = True    # Reduce names such as "xenium_4 liver" to "xenium_4".
METHOD_ALIAS = {}           # Example: {"cellpose2": "cellpose"}
DATASET_ALIAS = {}
WEIGHT_OVERRIDE = {}

MIN_METHODS_PER_CELL = 3    # Minimum methods required to rank a metric within a dataset.
MIN_DATASETS = 2            # Use a translucent dashed edge below this coverage.
SHOW_VALUE = False

CMAP = LinearSegmentedColormap.from_list(
    "lightRB", ["#8FB4D9", "#BBD0E4", "#EFEDEA", "#EFC3BE", "#DE9089"])
BAND_GRAY = "#F0F0F0"
EDGE = "#5A5A5A"
FIG_SCALE = 1.0
FONT_CANDIDATES = ["Arial", "Helvetica", "DejaVu Sans",
                   "Microsoft YaHei", "SimHei"]

# ══════════════════════════════════════════════════════════════════════════
# Utilities
# ══════════════════════════════════════════════════════════════════════════
def norm_col(c):
    return re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")

def pick(colmap, candidates):
    for c in candidates:
        k = norm_col(c)
        if k in colmap:
            return colmap[k]
    return None

DS_RE = re.compile(r"^([A-Za-z][A-Za-z0-9]*_\d+)")

def norm_dataset(x):
    x = str(x).strip()
    if not NORMALIZE_DATASET:
        return x
    m = DS_RE.match(x)
    return m.group(1) if m else x

def method_key(x):
    k = re.sub(r"[\s_\-]+", "", str(x).strip().lower())
    return METHOD_ALIAS.get(k, k)

def nice_label(nc):
    return nc.replace("_", " ").title().replace("Um", "μm")

# ══════════════════════════════════════════════════════════════════════════
# Read a panel's workbook
# ══════════════════════════════════════════════════════════════════════════
def read_sheet(panel):
    path = panel["path"]
    if not os.path.exists(path):
        print(f"  [Skip] File not found: {path}")
        return None, None
    with pd.ExcelFile(path) as xl:
        sh = resolve_sheet(xl, panel.get("sheet"))
        if sh is None:
            hit = [s for s in xl.sheet_names
                   if any(h in str(s).lower() or h in str(s)
                          for h in SUMMARY_HINT)]
            sh = hit[0] if hit else xl.sheet_names[0]
        if sh not in xl.sheet_names:
            print(f"  [Warning] Sheet {sh!r} was not found. Available sheets:")
            for s in xl.sheet_names:
                print(f"       {s}")
            return None, None
        d = canonicalize_columns(xl.parse(sh))
    print(f"  Sheet {sh!r}: {d.shape[0]} rows x {d.shape[1]} columns")
    return d, sh

def build_long(panel):
    """Return a wide table of methods, datasets, cell counts, metrics, and their definitions."""
    d, sh = read_sheet(panel)
    if d is None or len(d) == 0:
        return pd.DataFrame(), []
    cm = {norm_col(c): c for c in d.columns}
    mc, dc = pick(cm, ["method"]), pick(cm, ["dataset"])
    if mc is None or dc is None:
        print(f"  [Warning] Missing method or dataset column. Found: {list(d.columns)}")
        return pd.DataFrame(), []
    base = pd.DataFrame({
        "method_raw": d[mc].astype(str).str.strip(),
        "dataset": d[dc].astype(str).str.strip(),
    })
    gc = pick(cm, ["gt_cells", "n_gt", "gt_n"])
    base["gt_cells"] = pd.to_numeric(d[gc], errors="coerce") if gc else np.nan
    base = base[base.method_raw.notna() & (base.method_raw != "nan")]
    base["dataset"] = base.dataset.map(norm_dataset).replace(DATASET_ALIAS)
    base["mkey"] = base.method_raw.map(method_key)
    disp = {}
    for k, g in base.groupby("mkey"):
        c = Counter(g.method_raw)
        disp[k] = c.most_common(1)[0][0]
        if len(c) > 1:
            print(f"  [Case-insensitive merge] {dict(c)} -> {disp[k]!r}")
    base["method"] = base.mkey.map(disp)
    print(f"  Methods ({base.method.nunique()}): "
          f"{sorted(base.method.unique(), key=str.lower)}")
    print(f"  Datasets ({base.dataset.nunique()}): "
          f"{sorted(base.dataset.unique())}")
    # Collect candidate numeric columns under their normalized names.
    num = {}
    for c in d.columns:
        nc = norm_col(c)
        if nc in ("method", "dataset") or EXCLUDE_COL.match(nc):
            continue
        if EXCLUDE_GT.search(nc):        # Keep ground-truth columns out of metric selection.
            continue
        v = pd.to_numeric(d[c], errors="coerce")
        if v.notna().sum() == 0:
            continue
        num[nc] = v.reindex(base.index)
    wide = pd.concat([base.reset_index(drop=True),
                      pd.DataFrame(num).reset_index(drop=True)], axis=1)
    metrics = panel["metrics"]
    if metrics == "auto":
        metrics = pick_metrics(wide, list(num.keys()))
    else:
        out = []
        for m in metrics:
            col = pick({k: k for k in num}, m["cols"])
            if col is None:
                print(f"  [Warning] No column matched {m['key']}. Skipping the metric.")
                continue
            mm = dict(m)
            mm["col"] = col
            out.append(mm)
        metrics = out
    keep = ["method", "mkey", "dataset", "gt_cells"] + [m["col"]
                                                        for m in metrics]
    wide = wide[keep].copy()
    for m in metrics:
        wide[m["key"]] = wide[m["col"]]
    wide["_n"] = wide[[m["key"] for m in metrics]].notna().sum(1)
    wide = (wide.sort_values("_n", ascending=False)
                .drop_duplicates(["mkey", "dataset"])
                .drop(columns="_n").reset_index(drop=True))
    print(f"  {len(wide)} rows after deduplication")
    return wide, metrics

# ══════════════════════════════════════════════════════════════════════════
# Automatically select metrics
# ══════════════════════════════════════════════════════════════════════════
def pick_metrics(wide, cands):
    nmeth = wide.method.nunique()
    pairs = wide[["method", "dataset"]].drop_duplicates().shape[0]
    stat = []
    for c in cands:
        if EXCLUDE_GT.search(c):         # Exclude ground-truth columns at selection time as well.
            continue
        v = wide[c]
        ok = v.notna()
        if ok.sum() == 0:
            continue
        mcov = wide.loc[ok, "method"].nunique() / max(nmeth, 1)
        ccov = ok.sum() / max(pairs, 1)
        pref = (AUTO_PREFER.index(c) if c in AUTO_PREFER else 999)
        stat.append(dict(col=c, method_cover=mcov, cell_cover=ccov, pref=pref))
    st = pd.DataFrame(stat)
    if st.empty:
        print("  [Warning] No usable numeric columns.")
        return []
    print("\n  Candidate metrics (method coverage / cell coverage)")
    for _, r in st.sort_values(["pref", "cell_cover"],
                               ascending=[True, False]).iterrows():
        flag = ""
        if r.method_cover < AUTO_MIN_METHOD_COVER:
            flag = "  Below minimum method coverage"
        elif r.cell_cover < AUTO_MIN_CELL_COVER:
            flag = "  Below minimum cell coverage"
        print(f"    {r.col:28s} {r.method_cover:6.2f} {r.cell_cover:6.2f}"
              f"{flag}")
    elig = st[(st.method_cover >= AUTO_MIN_METHOD_COVER) &
              (st.cell_cover >= AUTO_MIN_CELL_COVER)]
    if elig.empty:
        print("  [Warning] No columns meet both thresholds. Sorting by cell coverage alone.")
        elig = st.sort_values("cell_cover", ascending=False).head(N_AUTO * 3)
    elig = elig.sort_values(["pref", "cell_cover"], ascending=[True, False])
    chosen = []
    for _, r in elig.iterrows():
        if len(chosen) >= N_AUTO:
            break
        red = None
        for ch in chosen:
            a, b = wide[r.col], wide[ch["col"]]
            m = a.notna() & b.notna()
            if m.sum() >= 5:
                rr = a[m].corr(b[m], method="spearman")
                if pd.notna(rr) and abs(rr) > REDUNDANT_R:
                    red = (ch["col"], rr)
                    break
        if red:
            print(f"    [Redundant] Spearman correlation for {r.col} and {red[0]} is "
                  f"{red[1]:+.3f}. Skipping.")
            continue
        hi = not bool(LOWER_IS_BETTER.search(r.col))
        chosen.append(dict(key=r.col, col=r.col, higher=hi,
                           label=nice_label(r.col)
                           + ("" if hi else "\n(lower better)")))
    print("\n  Automatically selected " + str(len(chosen)) + " metrics: "
          + ", ".join(f"{c['col']}{'' if c['higher'] else '↓'}"
                      for c in chosen))
    return chosen

# ══════════════════════════════════════════════════════════════════════════
# Weighted ranks
# ══════════════════════════════════════════════════════════════════════════
def dataset_weights(df):
    w = {}
    for ds, g in df.groupby("dataset"):
        if ds in WEIGHT_OVERRIDE:
            w[ds] = float(WEIGHT_OVERRIDE[ds])
            continue
        v = g.gt_cells.dropna()
        if len(v) == 0:
            w[ds] = 1.0
        else:
            vc = v.value_counts()
            w[ds] = float(vc.index[0]) if vc.iloc[0] > 1 else float(v.median())
    return w

def weighted_rank(df, weights, metrics):
    rows = []
    for m in metrics:
        k, hi = m["key"], m["higher"]
        for ds, g in df.groupby("dataset"):
            v = g[["method", k]].dropna()
            if len(v) < MIN_METHODS_PER_CELL:
                continue
            r = v[k].rank(ascending=not hi, method="average")   # Rank 1 is best.
            n = len(v)
            sc = 1.0 if n == 1 else (n - r) / (n - 1)           # Score 1 is best.
            for meth, rk, s in zip(v.method, r, sc):
                rows.append(dict(metric=k, dataset=ds, method=meth,
                                 rank=float(rk), n=n, score=float(s),
                                 w=weights.get(ds, 1.0)))
    long = pd.DataFrame(rows)
    if long.empty:
        return long, pd.DataFrame()
    recs = []
    for (mk, meth), g in long.groupby(["metric", "method"]):
        recs.append(dict(metric=mk, method=meth,
                         score=float(np.average(g.score, weights=g.w)),
                         mean_rank=float(np.average(g["rank"], weights=g.w)),
                         n_datasets=int(g.dataset.nunique()),
                         datasets=",".join(sorted(g.dataset))))
    return long, pd.DataFrame(recs)

# ══════════════════════════════════════════════════════════════════════════
# Superellipse
# ══════════════════════════════════════════════════════════════════════════
def _fill_ratio(n):
    return gamma(1 + 1 / n) ** 2 / gamma(1 + 2 / n)

_FILL_LO, _FILL_HI = _fill_ratio(2.0), 0.970

def exponent_for(s):
    s = float(np.clip(s, 0, 1))
    tgt = _FILL_LO + (_FILL_HI - _FILL_LO) * s
    if tgt <= _FILL_LO + 1e-9:
        return 2.0
    return brentq(lambda x: _fill_ratio(x) - tgt, 2.0, 80.0)

def superellipse(cx, cy, area, n, k=180):
    t = np.linspace(0, 2 * np.pi, k, endpoint=False)
    ct, st = np.cos(t), np.sin(t)
    x = np.sign(ct) * np.abs(ct) ** (2.0 / n)
    y = np.sign(st) * np.abs(st) ** (2.0 / n)
    a = np.sqrt(area / (4.0 * _fill_ratio(n)))
    return np.column_stack([cx + a * x, cy + a * y])

# ══════════════════════════════════════════════════════════════════════════
# Plotting
# ══════════════════════════════════════════════════════════════════════════
def set_font():
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    order = [f for f in FONT_CANDIDATES if f in have] or ["DejaVu Sans"]
    plt.rcParams["font.sans-serif"] = order + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return order[0]

AMAX, AMIN = 0.62, 0.055

def plot_panel(panel, agg, weights, df, metrics):
    side = panel.get("ylabel_side", "left")
    keys = [m["key"] for m in metrics if m["key"] in set(agg.metric)]
    labels = {m["key"]: m["label"] for m in metrics}
    order = sorted(agg.method.unique(), key=lambda s: s.lower())  # Alphabetical order.
    piv = agg.pivot(index="metric", columns="method", values="score")
    nds = agg.pivot(index="metric", columns="method", values="n_datasets")
    nm, nk = len(order), len(keys)
    fig, ax = plt.subplots(figsize=(max(6.0, 0.86 * nm + 3.4) * FIG_SCALE,
                                    max(3.4, 0.86 * nk + 1.9) * FIG_SCALE))
    for i in range(nk):
        if i % 2 == 0:
            ax.add_patch(plt.Rectangle((-0.62, i - 0.5), nm + 0.24, 1.0,
                                       facecolor=BAND_GRAY, edgecolor="none",
                                       zorder=0))
    norm = Normalize(0, 1)
    blanks = 0
    for i, k in enumerate(keys):
        for j, meth in enumerate(order):
            s = piv.loc[k, meth] if (k in piv.index
                                     and meth in piv.columns) else np.nan
            nd = nds.loc[k, meth] if (k in nds.index
                                      and meth in nds.columns) else np.nan
            if pd.isna(s):
                blanks += 1
                ax.plot(j, i, marker="x", ms=4.5, mew=1.0,
                        color="#B8B8B8", zorder=3)
                continue
            weak = (pd.isna(nd) or nd < MIN_DATASETS)
            poly = superellipse(j, i, AMIN + (AMAX - AMIN) * s,
                                exponent_for(s))
            ax.add_patch(Polygon(poly, closed=True, facecolor=CMAP(norm(s)),
                                 edgecolor=EDGE, linewidth=0.7,
                                 linestyle=(":" if weak else "-"),
                                 alpha=(0.55 if weak else 1.0), zorder=3))
            if SHOW_VALUE:
                ax.text(j, i, f"{s:.2f}", ha="center", va="center",
                        fontsize=6.2, zorder=4,
                        color=("#2B2B2B" if s < 0.7 else "#FFFFFF"))
    print(f"  Empty cells: {blanks} / {nk * nm}"
          + (" (none)" if blanks == 0 else " (marked with x)"))
    ax.set_xlim(-0.62, nm - 0.38)
    ax.set_ylim(nk - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks(range(nm))
    # Align the top tick labels with their column centers.
    # Use ha="left" and rotation_mode="anchor" for rotated labels.
    # This anchors the start of each label above its column center
    # and lets the label extend upward and to the right.
    ax.set_xticklabels(order, rotation=32, ha="left",
                       rotation_mode="anchor", fontsize=12)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.set_yticks(range(nk))
    ax.set_yticklabels([labels[k] for k in keys], fontsize=12)
    ax.yaxis.set_ticks_position(side)
    ax.yaxis.set_label_position(side)
    for lab in ax.get_yticklabels():
        lab.set_horizontalalignment("right" if side == "left" else "left")
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    lx = 0.985 if side == "left" else -0.185
    lg = fig.add_axes([lx, 0.30, 0.16, 0.46])
    lg.set_xlim(0, 1)
    lg.set_ylim(0, 1)
    lg.axis("off")
    lg.text(0.5, 1.0, "Weighted rank score", ha="center", va="top",
            fontsize=8.6, fontweight="bold")
    for s, y in zip([1.0, .75, .5, .25, .0], np.linspace(0.80, 0.24, 5)):
        poly = superellipse(0.30, y, (AMIN + (AMAX - AMIN) * s) * 0.030,
                            exponent_for(s))
        lg.add_patch(Polygon(poly, closed=True, facecolor=CMAP(norm(s)),
                             edgecolor=EDGE, linewidth=0.7))
        lg.text(0.56, y, f"{s:.2f}", va="center", fontsize=8)
    lg.text(0.5, 0.16, "1.00 = best rank\n0.00 = worst rank",
            ha="center", va="top", fontsize=7.4, color="#4A4A4A")
    lg.legend(handles=[
        Patch(facecolor="#EFEDEA", edgecolor=EDGE, ls=":", lw=0.7,
              label=f"< {MIN_DATASETS} datasets"),
        Line2D([], [], marker="x", ls="none", color="#B8B8B8",
               ms=5, mew=1.0, label="no data")],
        loc="lower center", bbox_to_anchor=(0.5, -0.06), frameon=False,
        fontsize=7.2, handlelength=1.3, handletextpad=0.6, labelspacing=0.7)
    tot = sum(weights.get(d, 0) for d in df.dataset.unique())
    ax.set_title(f"{panel.get('title', panel['name'])}  ·  "
                 f"{df.dataset.nunique()} datasets, {int(tot):,} GT cells  ·  "
                 f"weight ∝ GT cell count",
                 fontsize=8.6, color="#3C3C3C", pad=26,
                 loc=("left" if side == "left" else "right"))
    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        p = os.path.join(OUT_DIR, f"{panel['out']}.{ext}")
        fig.savefig(p, dpi=400, bbox_inches="tight", facecolor="white")
        print(f"  -> {p}")
    plt.close(fig)

# ══════════════════════════════════════════════════════════════════════════
def run(panel):
    print("\n" + "=" * 78)
    print(f"PANEL: {panel['name']}   ({os.path.basename(panel['path'])})")
    print("=" * 78)
    df, metrics = build_long(panel)
    if df.empty or not metrics:
        print("  No usable rows or metrics. Skipping.\n")
        return
    w = dataset_weights(df)
    print("\n  Dataset weights (ground-truth cell counts)")
    for k in sorted(w, key=lambda x: -w[x]):
        print(f"    {k:<16} {int(w[k]):>9,}   Methods "
              f"{df[df.dataset == k].method.nunique()}")
    long, agg = weighted_rank(df, w, metrics)
    if agg.empty:
        print(f"\n  No dataset and metric pair meets MIN_METHODS_PER_CELL="
              f"{MIN_METHODS_PER_CELL}\n")
        return
    print("\n  Weighted scores (1 is best, columns in alphabetical order)")
    p = agg.pivot(index="metric", columns="method", values="score")
    p = p[sorted(p.columns, key=lambda s: s.lower())]
    keys = [m["key"] for m in metrics if m["key"] in p.index]
    print(p.loc[keys].round(3).to_string())
    print("\n  Number of datasets covered")
    q = agg.pivot(index="metric", columns="method", values="n_datasets")
    print(q[sorted(q.columns, key=lambda s: s.lower())].loc[keys].to_string())
    os.makedirs(OUT_DIR, exist_ok=True)
    agg.to_csv(os.path.join(OUT_DIR, f"{panel['out']}_scores.csv"),
               index=False, encoding="utf-8-sig")
    long.to_csv(os.path.join(OUT_DIR, f"{panel['out']}_long.csv"),
                index=False, encoding="utf-8-sig")
    print()
    plot_panel(panel, agg, w, df, metrics)

def main():
    print(f"Font: {set_font()}")
    plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8,
                         "xtick.major.size": 0, "ytick.major.size": 0,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    for panel in PANELS:
        run(panel)
    print("\nDone.")

if __name__ == "__main__":
    main()
