# -*- coding: utf-8 -*-
"""
Scalability: runtime / CPU peak memory vs. number of cells in the ROI
Per-method linear regression in log-log space: log10(y) = beta * log10(N) + alpha
Regression equations are listed in a separate column outside the plotting area.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

# Parameters
CSV = Path.home() / "Desktop" / "segmentation_resources_14x31_combined.csv"
OUT_STEM = CSV.with_name("fig_resources_scalability_roi")

SHOW_METHODS = ["CellposeSAM", "Bering", "Proseg", "Baysor", "ComSeg"]  # Methods shown in the main figure.
SAVE_FULL = True       # Also save the all-method figure with the _all suffix and without equations.

FIG_W, FIG_H = 7.2, 2.6     # inch
FONT = 6
LW_MAIN = 0.9               # Line width in the main figure.
LW_FULL = 0.6               # Line width in the supplementary figure.

DATA_COLS = ["id", "platform", "species", "tissue", "resolution", "n_cells", "n_genes", "n_transcripts"]
DATA = [
    (1,  "Xenium",     "Human", "Breast Cancer",       "≤1 cell",    209467,   541,    64_581_006),
    (2,  "Xenium",     "Human", "Colon",               "≤1 cell",    219797,   541,    82_549_008),
    (3,  "Xenium",     "Human", "Liver",               "≤1 cell",    239271,   541,    25_424_111),
    (4,  "Xenium",     "Mouse", "Brain",               "≤1 cell",     63173, 13780,   188_540_362),
    (5,  "Xenium",     "Human", "Pancreatic Cancer",   "≤1 cell",    190965,   538,    28_455_659),
    (6,  "Xenium",     "Human", "Lymph Node",          "≤1 cell",      2442,  4509,       838_883),
    (7,  "Xenium",     "Human", "Prostate Cancer",     "≤1 cell",    193000, 10017,    59_727_355),
    (8,  "Xenium",     "Human", "Kidney Cancer",       "≤1 cell",    465534,   543,    77_056_936),
    (9,  "Xenium",     "Human", "Skin Melanoma",       "≤1 cell",    112551, 10017,    74_011_892),
    (10, "Xenium",     "Human", "Multimodal Tissue",   "≤1 cell",    405927,  5001,   349_884_289),
    (11, "CosMx",      "Human", "Brain",               "≤1 cell",    188686,  6622,   163_339_286),
    (12, "CosMx",      "Human", "Lymph Node",          "≤1 cell",   1852946,  6175, 1_413_412_378),
    (13, "CosMx",      "Human", "Pancreas (WTx)",      "≤1 cell",     48944, 18946,    65_794_237),
    (14, "MERFISH",    "Human", "Liver (Cancer)",      "≤1 cell",    568355,   500,   272_021_991),
    (15, "MERFISH",    "Human", "Liver",               "≤1 cell",    598141,   500,   283_068_068),
    (16, "MERFISH",    "Human", "Lung Cancer",         "≤1 cell",    353762,   500,   144_388_044),
    (17, "MERFISH",    "Mouse", "Brain",               "≤1 cell",     78329,   483,    54_712_414),
    (18, "MERFISH",    "Human", "Colon 1",             "≤1 cell",    677451,   500,   411_716_053),
    (19, "MERFISH",    "Human", "Colon 2",             "≤1 cell",    817588,   500,   507_576_479),
    (20, "MERFISH",    "Human", "Melanoma",            "≤1 cell",    468138,   500,   160_181_929),
    (21, "MERFISH",    "Human", "Ovarian 1",           "≤1 cell",    358485,   500,   197_365_319),
    (22, "MERFISH",    "Human", "Ovarian 2",           "≤1 cell",    254347,   500,   115_559_393),
    (23, "MERFISH",    "Human", "Prostate 1",          "≤1 cell",    721668,   500,   291_996_280),
    (24, "MERFISH",    "Human", "Prostate 2",          "≤1 cell",    993825,   500,   221_331_615),
    (25, "MERFISH",    "Human", "Uterine",             "≤1 cell",    843285,   500,   374_580_211),
    (26, "MERFISH",    "Human", "Breast Cancer",       "≤1 cell",    713121,   500,   490_398_542),
    (27, "Stereo-seq", "Mouse", "Embryo",               "0.5 µm/bin", 1191859, 29082, 1_092_062_636),
    (28, "Stereo-seq", "Mouse", "Midbrain (E14.5E1S3)", "0.5 µm/bin",    4872, 18698,     3_362_914),
    (29, "Stereo-seq", "Mouse", "Midbrain (E16.5E1S3)", "0.5 µm/bin",    6892, 21202,     8_031_385),
    (30, "Stereo-seq", "Mouse", "Midbrain (E16.5E2S7)", "0.5 µm/bin",    7960, 21370,     7_602_540),
    (31, "STARmap",    "Mouse", "Brain",                "≤1 cell",      1424,  1019,       471_295),
]

CSV2DATA = {
    "xenium_1": 5, "xenium_2": 1, "xenium_3": 6, "xenium_4": 4, "xenium_5": 3,
    "xenium_6": 2, "xenium_7": 7, "xenium_8": 8, "xenium_9": 9, "xenium_10": 10,
    "cosmx_human_brain": 11,
    "cosmx_2": 12,
    "cosmx_pancreas": 13,
    "merfish_liver1": 14, "merfish_liver2": 15, "merfish_lung": 16, "merfish_mouse_brain": 17,
    "merfish_colon1": 18, "merfish_colon2": 19, "merfish_melanoma": 20,
    "merfish_ovarian1": 21, "merfish_ovarian2": 22,
    "merfish_prostate1": 23, "merfish_prostate2": 24, "merfish_uterian": 25, "merfish_breast": 26,
    "stereo_mouse_brain": 27,
    "stereo_E14.5_E1S3": 28, "stereo_E16.5_E1S3": 29,
    "stereo_E16.5_E2S6": 30,       # The CSV label is E2S6. The sample is E2S7.
    "starmap_BY1": 31,
}

ROI_CELLS = {
    "xenium_1": 190965,            # Nine rows report the whole-slide count of 190965, one reports 19749. Verify the ROI count.
    "xenium_2": 8809,
    "xenium_3": 2442,
    "xenium_4": 19004,
    "xenium_5": 11975,
    "xenium_6": 27983,
    "xenium_7": 22331,
    "xenium_8": 33002,
    "xenium_9": 17608,
    "xenium_10": 36216,
    "cosmx_pancreas": 48944,       # cosmx_1 in the ground-truth table.
    "cosmx_2": 9794,               # cosmx_2 in the ground-truth table.
    "cosmx_human_brain": 10359,    # cosmx_3 in the ground-truth table. Verify this count.
    "merfish_liver1": 8444,        # merfish_1 in the ground-truth table. Verify this count.
    "merfish_liver2": 6431,        # merfish_2 in the ground-truth table. Verify this count.
    "merfish_lung": 7969,          # merfish_3 in the ground-truth table. Verify this count.
    "merfish_mouse_brain": 11217,  # merfish_4 in the ground-truth table. Verify this count.
    "merfish_colon1": 14160,
    "merfish_colon2": 10509,
    "merfish_melanoma": 10348,
    "merfish_ovarian1": 1385,
    "merfish_ovarian2": 1497,
    "merfish_prostate1": 11148,
    "merfish_prostate2": 12865,
    "merfish_uterian": 14247,
    "merfish_breast": 7524,
    "stereo_E16.5_E1S3": 6229,     # stereo_1 in the ground-truth table.
    "stereo_E14.5_E1S3": 4872,     # stereo_2 in the ground-truth table.
    "stereo_E16.5_E2S6": 7960,     # stereo_3 in the ground-truth table.
    "stereo_mouse_brain": 11333,   # stereo_4 in the ground-truth table.
    "starmap_BY1": 1365,
}

PREFIX2PLAT = {"xenium": "Xenium", "cosmx": "CosMx", "merfish": "MERFISH",
               "stereo": "Stereo-seq", "starmap": "STARmap"}
OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#000000"]

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.default": "regular",
    "font.size": FONT,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})

# Read and parse the resource CSV
meta = pd.DataFrame(DATA, columns=DATA_COLS).set_index("id")

df = pd.read_csv(CSV, encoding="utf-8-sig")
df.columns = ["method", "dataset", "time", "cpu", "gpu"]
df["dataset"] = df["dataset"].str.strip()

num_re = r"^\s*(\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*([A-Za-z]+)\s*$"
for col, unit in [("time", "s"), ("cpu", "GiB"), ("gpu", "GiB")]:
    s = df[col]
    ext = s.str.extract(num_re)
    bad = s.notna() & ext[0].isna()
    if bad.any():
        raise ValueError(f"[{col}] Could not parse entries: {s[bad].unique()[:10]}")
    if set(ext[1].dropna()) - {unit}:
        raise ValueError(f"[{col}] Unexpected units: {set(ext[1].dropna())}")
    df[col] = ext[0].astype(float)
df = df.drop_duplicates(["method", "dataset"], keep="first")

# Validate dataset mappings and cell counts
for name, dct in [("CSV2DATA", CSV2DATA), ("ROI_CELLS", ROI_CELLS)]:
    miss = set(df["dataset"]) - set(dct)
    if miss:
        raise ValueError(f"{name} is missing these datasets: {miss}")
if len(set(CSV2DATA.values())) != len(CSV2DATA):
    raise ValueError("Multiple CSV2DATA entries map to the same DATA ID")

for d, i in CSV2DATA.items():
    if PREFIX2PLAT[d.split("_")[0].lower()] != meta.at[i, "platform"]:
        raise ValueError(f"Platform mismatch: {d} maps to ID {i} ({meta.at[i, 'platform']})")
    roi, full = ROI_CELLS[d], meta.at[i, "n_cells"]
    if roi > full:
        raise ValueError(f"{d}: ROI cell count {roi} exceeds the full dataset count {full}. Check the mapping.")
    if roi == full:
        print(f"[Info] {d}: the ROI and full dataset have the same cell count ({roi})")

df["roi_cells"] = df["dataset"].map(ROI_CELLS).astype(float)

all_methods = df.groupby("method")["time"].median().sort_values().index.tolist()
bad_sel = set(SHOW_METHODS) - set(all_methods)
if bad_sel:
    raise ValueError(f"SHOW_METHODS includes methods absent from the CSV: {bad_sel}")
sel_methods = [mm for mm in all_methods if mm in SHOW_METHODS]   # Sort by median runtime.

# Fit the regressions
YVARS = [("time", "Runtime", "t", "s"),
         ("cpu", "CPU peak memory (GiB)", "M", "GiB")]


def loglog_fit(x, y):
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.unique(x).size < 2:
        return None
    lx, ly = np.log10(x), np.log10(y)
    b, a = np.polyfit(lx, ly, 1)
    pred = a + b * lx
    ss_tot = ((ly - ly.mean()) ** 2).sum()
    r2 = 1 - ((ly - pred) ** 2).sum() / ss_tot if ss_tot > 0 else np.nan
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    rho = np.corrcoef(rx, ry)[0, 1] if (rx.std() > 0 and ry.std() > 0) else np.nan
    return dict(slope=b, intercept=a, r2=r2, spearman_rho=rho, n=len(x),
                xmin=x.min(), xmax=x.max())


FITS = {}
rows = []
for mm in all_methods:
    for yc, *_ in YVARS:
        d = df[df["method"] == mm][["roi_cells", yc]].dropna()
        d = d[d[yc] > 0]
        fit = loglog_fit(d["roi_cells"].to_numpy(float), d[yc].to_numpy(float))
        FITS[(mm, yc)] = fit
        if fit is not None:
            rows.append(dict(method=mm, metric=yc, **fit))

fits = pd.DataFrame(rows)
fits_path = OUT_STEM.with_name(OUT_STEM.name + "_fits.csv")
fits.to_csv(fits_path, index=False, encoding="utf-8-sig")
print(fits.pivot_table(index="method", columns="metric", values=["slope", "r2"]).round(2))
print("Saved:", fits_path)


# Plotting utilities
def set_fixed_log_ticks(axis_obj, lims, cands, labels):
    lo, hi = lims
    sel = [(t, l) for t, l in zip(cands, labels) if lo <= t <= hi]
    if len(sel) >= 2:
        t, l = zip(*sel)
        axis_obj.set_major_locator(FixedLocator(t))
        axis_obj.set_major_formatter(FixedFormatter(l))
        axis_obj.set_minor_locator(NullLocator())


def make_style(mlist):
    if len(mlist) <= len(OKABE_ITO):
        return {mm: dict(color=OKABE_ITO[i], ls="-") for i, mm in enumerate(mlist)}
    return {mm: dict(color=OKABE_ITO[i % 7], ls="-" if i < 7 else "--") for i, mm in enumerate(mlist)}


TIME_C = [1, 10, 60, 600, 3600, 86400, 604800]
TIME_L = ["1 s", "10 s", "1 min", "10 min", "1 h", "1 d", "1 wk"]
MEM_C = [0.1, 0.3, 1, 2, 3, 5, 10, 20, 30, 50, 100, 300]
MEM_L = ["0.1", "0.3", "1", "2", "3", "5", "10", "20", "30", "50", "100", "300"]
CELL_C = [1e3, 3e3, 1e4, 3e4, 1e5, 3e5]
CELL_L = ["1k", "3k", "10k", "30k", "100k", "300k"]
YTICKS = {"time": (TIME_C, TIME_L), "cpu": (MEM_C, MEM_L)}


def plot_regressions(axes, mlist, style, lw):
    for c, (yc, ylab, _, _) in enumerate(YVARS):
        ax = axes[c]
        for mm in mlist:
            fit = FITS[(mm, yc)]
            if fit is None:
                continue
            xx = np.logspace(np.log10(fit["xmin"]), np.log10(fit["xmax"]), 50)
            yy = 10 ** (fit["intercept"] + fit["slope"] * np.log10(xx))
            ax.plot(xx, yy, color=style[mm]["color"], ls=style[mm]["ls"], lw=lw,
                    solid_capstyle="round", zorder=2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Number of cells in ROI")
        ax.set_ylabel(ylab)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.5)
        xl, yl = ax.get_xlim(), ax.get_ylim()
        set_fixed_log_ticks(ax.xaxis, xl, CELL_C, CELL_L)
        set_fixed_log_ticks(ax.yaxis, yl, *YTICKS[yc])
        ax.set_xlim(xl)
        ax.set_ylim(yl)
        ax.text(-0.28, 1.04, "ab"[c], transform=ax.transAxes,
                fontsize=FONT + 2, fontweight="bold", va="bottom")


def eq_text(sym, fit):
    if fit is None:
        return f"{sym}: insufficient data"
    sign = "+" if fit["intercept"] >= 0 else "−"
    return (f"log$_{{10}}${sym} = {fit['slope']:.2f} log$_{{10}}$N {sign} "
            f"{abs(fit['intercept']):.2f}   (R$^2$ = {fit['r2']:.2f}, n = {fit['n']})")


def save(fig, stem):
    for ext, kw in [(".pdf", {}), (".svg", {}), (".png", {"dpi": 600})]:
        out = stem.with_suffix(ext)
        fig.savefig(out, **kw)
        print("Saved:", out)
    plt.close(fig)


# Main figure with two panels and a column for regression equations
def make_main_figure(mlist, stem, lw):
    style = make_style(mlist)
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    top, bottom = 0.90, 0.17
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25], left=0.075, right=0.995,
                          top=top, bottom=bottom, wspace=0.42)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    tax = fig.add_subplot(gs[0, 2])
    tax.axis("off")
    tax.set_xlim(0, 1)
    tax.set_ylim(0, 1)

    plot_regressions(axes, mlist, style, lw)

    # Regression equations
    n_lines = 2 + 3 * len(mlist)
    avail_in = FIG_H * (top - bottom)
    lh = min((FONT * 1.30 / 72) / avail_in, 1.0 / (n_lines + 0.4 * len(mlist)))
    y = 1.0
    tax.text(0.0, y, r"Fit: log$_{10}$y = β log$_{10}$N + α", ha="left", va="top",
             fontsize=FONT, fontweight="bold")
    y -= lh
    tax.text(0.0, y, "N, cells in ROI; t, runtime (s); M, CPU peak memory (GiB)",
             ha="left", va="top", fontsize=FONT - 0.5, color="#555555")
    y -= lh * 1.4
    for mm in mlist:
        st = style[mm]
        tax.add_line(Line2D([0.0, 0.07], [y - lh * 0.45, y - lh * 0.45], color=st["color"],
                            ls=st["ls"], lw=lw + 0.3, transform=tax.transAxes))
        tax.text(0.09, y, mm, ha="left", va="top", fontsize=FONT, fontweight="bold",
                 color=st["color"])
        y -= lh
        tax.text(0.09, y, eq_text("t", FITS[(mm, "time")]), ha="left", va="top", fontsize=FONT - 0.3)
        y -= lh
        tax.text(0.09, y, eq_text("M", FITS[(mm, "cpu")]), ha="left", va="top", fontsize=FONT - 0.3)
        y -= lh * 1.4

    save(fig, stem)


# Supplementary figure with all methods and a bottom legend
def make_full_figure(mlist, stem, lw):
    style = make_style(mlist)
    ncol = 5
    n_leg_rows = int(np.ceil(len(mlist) / ncol))
    fig_w, fig_h = FIG_W * 0.68, FIG_H + 0.12 * n_leg_rows
    fig, axes = plt.subplots(1, 2, figsize=(fig_w, fig_h))
    fig.subplots_adjust(left=0.11, right=0.99, top=0.92,
                        bottom=0.17 + 0.05 * n_leg_rows, wspace=0.42)
    plot_regressions(axes, mlist, style, lw)
    handles = [Line2D([], [], color=style[mm]["color"], ls=style[mm]["ls"], lw=lw + 0.2, label=mm)
               for mm in mlist]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=ncol,
               frameon=False, handlelength=2.6, columnspacing=1.2, labelspacing=0.5)
    save(fig, stem)


make_main_figure(sel_methods, OUT_STEM, LW_MAIN)
if SAVE_FULL:
    make_full_figure(all_methods, OUT_STEM.with_name(OUT_STEM.name + "_all"), LW_FULL)