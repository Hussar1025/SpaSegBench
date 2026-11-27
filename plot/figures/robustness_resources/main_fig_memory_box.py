# -*- coding: utf-8 -*-
"""
Peak CPU memory by method, shown as boxplots in a single figure
  * Each box shows peak CPU memory across a method's completed datasets on a logarithmic axis.
  * Points are colored by platform. A diamond with a black outline marks the whole-slide Xenium pancreatic cancer dataset.
  * The dashed line marks the 256 GiB workstation limit. A vertical line separates transcript-level and image-based methods.
Save PDF and PNG with Arial Regular. Expand the figure and redraw if text labels overlap.
Run python main_fig_memory_box.py from the directory containing supp_common.py and robustness_bars.py.
"""
import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import supp_common as C

OUT_DIR = C.OUT_DIR
OUT_NAME = "main_fig_memory_box"
FONT = 7
FIG_W, FIG_H = 7.2, 3.0
WHOLE_SLIDE = "xenium_1"
WORKSTATION_GIB = 256

mpl.rcParams.update({
    "font.family": "Arial", "font.sans-serif": ["Arial"], "font.size": FONT, "font.weight": "normal",
    "font.style": "normal", "axes.titleweight": "normal", "axes.labelweight": "normal",
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial", "mathtext.default": "regular",
    "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def text_overlaps(fig):
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(rend) for t in fig.findobj(mpl.text.Text)
             if t.get_visible() and t.get_text().strip()]
    return sum(boxes[i].overlaps(boxes[j]) for i in range(len(boxes)) for j in range(i + 1, len(boxes)))


def draw(fig, res):
    ax = fig.add_axes([0.08, 0.30, 0.74, 0.62])
    methods = [m for m in C.ORDER if (res.method == m).any()]
    rng = np.random.default_rng(0)
    data = [res[res.method == m].cpu_gib.dropna().to_numpy() for m in methods]
    bp = ax.boxplot(data, positions=range(len(methods)), widths=0.6, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", lw=0.9), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6),
                    boxprops=dict(lw=0.6), zorder=2)
    for patch in bp["boxes"]:
        patch.set_facecolor("white"); patch.set_edgecolor("black")
    for j, m in enumerate(methods):
        g = res[(res.method == m)].dropna(subset=["cpu_gib"])
        other = g[g.ds != WHOLE_SLIDE]
        ax.scatter(j + rng.uniform(-0.18, 0.18, len(other)), other.cpu_gib, s=6,
                   c=[C.PLAT_COLOR.get(p, "#9E9E9E") for p in other.platform], edgecolor="black", linewidth=0.2,
                   zorder=3)
        ws = g[g.ds == WHOLE_SLIDE]
        if len(ws):
            ax.scatter([j], ws.cpu_gib, s=16, marker="D", facecolor="white", edgecolor="black", linewidth=0.7,
                       zorder=4)
    ax.set_yscale("log")
    ax.axhline(WORKSTATION_GIB, color="black", lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.text(-0.45, WORKSTATION_GIB * 1.08, f"{WORKSTATION_GIB} GiB", ha="left", va="bottom",
            fontsize=FONT - 1.5, color="#4D4D4D")
    n_tx = sum(C.CAT_OF[m] != "Image-based" for m in methods)
    if 0 < n_tx < len(methods):
        ax.axvline(n_tx - 0.5, color="black", lw=0.5, zorder=1)
    ax.set_xticks(range(len(methods))); ax.set_xticklabels(methods, rotation=90)
    ax.set_xlim(-0.6, len(methods) - 0.4)
    ax.set_ylabel("Peak CPU memory (GiB)")
    ax.grid(axis="y", color="#E5E5E5", lw=0.5, zorder=0)
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.6)
    plat_h = [Line2D([], [], ls="", marker="o", ms=3.5, mfc=C.PLAT_COLOR[p], mec="black", mew=0.2,
                     label=C.PLAT_NAME[p]) for p in C.PLAT_ORDER]
    ws_h = [Line2D([], [], ls="", marker="D", ms=4, mfc="white", mec="black", mew=0.7,
                   label="Whole slide\n(Xenium pancreatic cancer)")]
    fig.legend(handles=plat_h + ws_h, loc="upper left", bbox_to_anchor=(0.835, 0.93), frameon=False,
               fontsize=FONT - 1, title="Dataset", title_fontsize=FONT - 1)


def main():
    acc = C.load_accuracy()
    meta = C.dataset_table(acc)
    res = C.load_resources().join(meta, on="ds")
    w, h = FIG_W, FIG_H
    for attempt in range(8):
        fig = plt.figure(figsize=(w, h))
        draw(fig, res)
        n = text_overlaps(fig)
        if n == 0:
            break
        print(f"Layout attempt {attempt + 1} has {n} text overlaps. Enlarging the figure and retrying.")
        plt.close(fig)
        w, h = w * 1.06, h * 1.06
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext, kw in [(".pdf", {}), (".png", {"dpi": 600})]:
        p = os.path.join(OUT_DIR, OUT_NAME + ext)
        fig.savefig(p, bbox_inches="tight", facecolor="white", **kw)
        print("Saved:", p)
    plt.close(fig)
    s = res.groupby("method").cpu_gib.agg(["median", "max", "count"]).reindex(C.ORDER).round(1)
    print(s.to_string())


if __name__ == "__main__":
    main()
