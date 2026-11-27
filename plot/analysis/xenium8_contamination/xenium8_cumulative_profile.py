#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standalone cumulative profiles for Xenium 8 (ccRCC), adapted from the v4 contamination analysis.

Changes since v4
  * Increase the number of bins by DENSITY. Set DENSITY=1 to reproduce the v4 binning.
      Boundary distance: inside bins are 0.5/DENSITY µm and outside bins are (1/3)/DENSITY µm.
      Relative distance: inside bins are 0.05/DENSITY and outside bins are (0.05/3)/DENSITY.
    Boundary distance spans -10 to +10/3 µm. Relative distance spans 0 to 4/3.
  * Export cum_points_data.csv with one row per curve point for each method, case,
    distance mode, and transcript type (foreign or own).
  * Use the same cell selection, signed distances, relative distances, and cumulative counts as v4.
    Ambient density is only used for the joint plots.

Output files
  OUTDIR/cum_dense_{boundary|relative}_{case}.pdf / .png
  OUTDIR/cum_points_data.csv
Run python common.py --check to inspect each method's inputs before running this script.
"""
import os
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "DejaVu Sans"]
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300

from panel import OUTDIR, LINEAGES, CASES, MCOL, DISPLAY, MIN_TX, MIN_OWN
from common import (log, protein_pos, get_mask, all_methods,
                    load_transcripts, cell_table, protein_identity)

# ---------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------
DENSITY = 5                 # Bin density relative to v4.
MS_PT = 2.0                 # Smaller markers keep denser curves readable.
OUT_PREFIX = "cum_dense"    # Write figures alongside the v4 cum_*.pdf files.
CSV_NAME = "cum_points_data.csv"

# Minimum cell count and exceptions from v4.
MIN_CELLS = 30
FORCE_KEEP = {("dissect", "Myeloid")}

_IN_UM = 10.0
_OUT_UM = _IN_UM / 3.0
_REL_OUT = 1.0 / 3.0


def _bins(lo, mid, hi, step_in, step_out):
    """Use step_in below mid and step_out above it. linspace avoids accumulated rounding error.
    DENSITY=1 reproduces the bin boundaries of the v4 arange implementation."""
    n_in = int(round((mid - lo) / step_in))
    n_out = int(round((hi - mid) / step_out))
    return np.concatenate([np.linspace(lo, mid, n_in + 1)[:-1],
                           np.linspace(mid, hi, n_out + 1)])


BIN_B = _bins(-_IN_UM, 0.0, _OUT_UM, 0.5 / DENSITY, (1.0 / 3.0) / DENSITY)
BIN_R = _bins(0.0, 1.0, 1.0 + _REL_OUT, 0.05 / DENSITY, (0.05 / 3.0) / DENSITY)
MID_B = 0.5 * (BIN_B[1:] + BIN_B[:-1])
MID_R = 0.5 * (BIN_R[1:] + BIN_R[:-1])
I0 = int(np.clip(np.searchsorted(BIN_B, 0.0) - 1, 0, len(MID_B) - 1))
I1 = int(np.clip(np.searchsorted(BIN_R, 1.0) - 1, 0, len(MID_R) - 1))


# =====================================================================
def compute():
    log(f"== Binning == boundary: {len(MID_B)} points, relative: {len(MID_R)} points "
        f"(DENSITY={DENSITY})")
    log("== Protein-positive regions ==")
    posmap = {c: protein_pos(ch) for c, (ch, _) in CASES.items()}
    log("\n== Transcripts ==")
    g, tix, tiy, gm, expect = load_transcripts()

    methods, skipped, store = [], {}, {}
    for name in all_methods():
        log(f"\n#### {DISPLAY.get(name, name)} ####")
        try:
            mask = get_mask(name)
        except Exception as e:
            log(f"  [Skip] {type(e).__name__}: {e}")
            skipped[name] = str(e)
            continue
        methods.append(name)
        tab = cell_table(mask, tix, tiy, gm, posmap)
        ident = protein_identity(tab)
        cnt = tab["cnt"]
        tot_lin = np.sum([cnt[a] for a in LINEAGES], 0)
        px = tab["px_um"]
        imax = tab["idx_map"].size - 1

        for cname, (_ch, self_lin) in CASES.items():
            sel = ident == cname
            own = cnt[self_lin]
            ev = sel & (own >= MIN_OWN) & (tot_lin >= MIN_TX)
            n_cell = int(ev.sum())
            forced = (name, cname) in FORCE_KEEP
            if n_cell == 0 or (n_cell < MIN_CELLS and not forced):
                log(f"  {cname}: too few cells ({n_cell}). Skipping.")
                continue
            if n_cell < MIN_CELLS:
                log(f"  {cname}: keeping {n_cell} cells below the minimum of {MIN_CELLS} under FORCE_KEEP")

            keep_lab = tab["labels"][ev]
            binary = np.isin(mask, keep_lab)
            dist, (iy_n, ix_n) = ndi.distance_transform_edt(~binary,
                                                            return_indices=True)
            # Signed distance is negative inside a cell and positive outside.
            sd = np.where(binary, -ndi.distance_transform_edt(binary) * px, dist * px)

            frn_tx = np.zeros(len(g), bool)
            for a in LINEAGES:
                if a != self_lin:
                    frn_tx |= gm[a]
            own_m = gm[self_lin]

            d_tx = sd[tab["my"], tab["mx"]]
            hb_o, _ = np.histogram(d_tx[own_m], bins=BIN_B)
            hb_f, _ = np.histogram(d_tx[frn_tx], bins=BIN_B)

            area_px_cell = np.bincount(
                tab["idx_map"][mask[np.nonzero(binary)]],
                minlength=tab["nl"]).astype(np.float32)
            R_cell = np.sqrt(np.clip(area_px_cell * px ** 2, 1e-9, None) / np.pi)
            owner_all = np.where(binary, mask, mask[iy_n, ix_n])
            R_map = R_cell[tab["idx_map"][np.clip(owner_all, 0, imax)]]
            rel = 1.0 + d_tx / np.clip(R_map[tab["my"], tab["mx"]], 1e-6, None)
            hr_o, _ = np.histogram(rel[own_m], bins=BIN_R)
            hr_f, _ = np.histogram(rel[frn_tx], bins=BIN_R)

            log(f"  {cname}: {n_cell} cells")
            store[(name, cname)] = dict(
                self_lin=self_lin, n_cell=n_cell,
                R_med=float(np.median(R_cell[ev])),
                hb_own=hb_o, hb_frn=hb_f, hr_own=hr_o, hr_frn=hr_f,
                cum_b_own=np.cumsum(hb_o) / n_cell,
                cum_b_frn=np.cumsum(hb_f) / n_cell,
                cum_r_own=np.cumsum(hr_o) / n_cell,
                cum_r_frn=np.cumsum(hr_f) / n_cell)
    if skipped:
        log("\n== Skipped methods ==")
        for k, v in skipped.items():
            log(f"  {DISPLAY.get(k, k)}: {v}")
    return methods, store


# =====================================================================
def _mode_arrays(d, mode):
    if mode == "boundary":
        return (BIN_B, MID_B, d["hb_own"], d["hb_frn"],
                d["cum_b_own"], d["cum_b_frn"], I0, 0.0)
    return (BIN_R, MID_R, d["hr_own"], d["hr_frn"],
            d["cum_r_own"], d["cum_r_frn"], I1, 1.0)


def plot_cumulative(methods, store):
    for mode in ("boundary", "relative"):
        for cname in CASES:
            have = [m for m in methods if (m, cname) in store]
            if not have:
                continue
            fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.2),
                                     constrained_layout=True)
            lines = []
            for name in have:
                d = store[(name, cname)]
                c = MCOL.get(name, "#333333")
                _edges, mid, _ho, _hf, co, cf, i, x0 = _mode_arrays(d, mode)
                axes[0].plot(mid, cf, "-o", ms=MS_PT, lw=1.9, color=c,
                             label=DISPLAY.get(name, name))
                axes[1].plot(mid, co, "-o", ms=MS_PT, lw=1.9, color=c,
                             label=DISPLAY.get(name, name))
                axes[0].plot([x0], [cf[i]], "o", ms=8, mfc="white", mec=c, mew=2,
                             zorder=5)
                axes[1].plot([x0], [co[i]], "o", ms=8, mfc="white", mec=c, mew=2,
                             zorder=5)
                lines.append(f"{DISPLAY.get(name, name):<12s}  "
                             f"own {co[i]:6.1f}   foreign {cf[i]:6.1f}   "
                             f"ratio {cf[i]/max(co[i],1e-9):5.2f}   "
                             f"R {d['R_med']:4.1f}um   n={d['n_cell']}")
            self_lin = CASES[cname][1]
            for ax, ttl in [(axes[0], "foreign-lineage transcripts"),
                            (axes[1], f"own ({self_lin}) transcripts")]:
                ax.axvline(0.0 if mode == "boundary" else 1.0, color="#333333",
                           ls="-", lw=1.4, alpha=0.7)
                if mode == "boundary":
                    ax.set_xlabel("signed distance to cell boundary (um)\n"
                                  "negative = inside,  positive = outside")
                    ax.set_xlim(BIN_B[0], BIN_B[-1])
                    ax.set_xticks(np.arange(-_IN_UM, _OUT_UM + 0.1, 2.0))
                else:
                    ax.set_xlabel("normalised distance  "
                                  "(0 = centre, 1 = boundary)")
                    ax.set_xlim(0, 1.0 + _REL_OUT)
                    ax.set_xticks(np.round(np.arange(0, 1.0 + _REL_OUT + 0.01,
                                                     0.25), 2))
                ax.set_ylabel("cumulative transcripts per cell")
                ax.set_title(ttl, fontsize=11)
                ax.grid(alpha=0.25)
                ax.set_ylim(bottom=0)
            h, l = axes[1].get_legend_handles_labels()
            leg = fig.legend(h, l, loc="center left", bbox_to_anchor=(1.0, 0.5),
                             frameon=False, fontsize=10)
            fig.canvas.draw()
            lb = leg.get_window_extent(renderer=fig.canvas.get_renderer()) \
                .transformed(fig.transFigure.inverted())
            fig.text(lb.x1 + 0.012, 0.5, "At boundary\n" + "\n".join(lines),
                     transform=fig.transFigure, ha="left", va="center",
                     fontsize=9, family="monospace", color="#333333")
            fig.suptitle(f"{cname} cells: cumulative transcripts "
                         f"({'origin = boundary' if mode=='boundary' else 'normalised distance'})",
                         fontsize=12)
            fp = os.path.join(OUTDIR,
                              f"{OUT_PREFIX}_{mode}_{cname.replace('/', '_')}.pdf")
            fig.savefig(fp, bbox_inches="tight", dpi=600)
            fig.savefig(fp.replace(".pdf", ".png"), bbox_inches="tight", dpi=400)
            plt.close(fig)
            log(f">>> {fp}")


def save_cum_points(methods, store):
    """Write one row per curve point, distance mode, case, method, and transcript type."""
    frames = []
    for mode in ("boundary", "relative"):
        x_unit = "um" if mode == "boundary" else "normalised (0=centre, 1=boundary)"
        for cname in CASES:
            for name in methods:
                if (name, cname) not in store:
                    continue
                d = store[(name, cname)]
                edges, mid, h_own, h_frn, co, cf, i, _x0 = _mode_arrays(d, mode)
                n = len(mid)
                for grp, h, cum in (("foreign", h_frn, cf), ("own", h_own, co)):
                    frames.append(pd.DataFrame(dict(
                        mode=mode, x_unit=x_unit, case=cname,
                        method=name, display=DISPLAY.get(name, name),
                        self_lineage=d["self_lin"], transcript_group=grp,
                        point_index=np.arange(n),
                        bin_left=edges[:-1], bin_right=edges[1:], x_mid=mid,
                        count_in_bin=h.astype(np.int64),
                        cum_count=np.cumsum(h).astype(np.int64),
                        cum_per_cell=cum,
                        is_boundary_point=(np.arange(n) == i),
                        n_cell=d["n_cell"], R_med_um=d["R_med"])))
    fp = os.path.join(OUTDIR, CSV_NAME)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(fp, index=False)
    log(f">>> {fp} ({len(df)} rows)")


def main():
    methods, store = compute()
    if not store:
        raise SystemExit("No method produced results. Run python common.py --check to inspect inputs.")
    log("\n== Plotting ==")
    plot_cumulative(methods, store)
    save_cum_points(methods, store)


if __name__ == "__main__":
    main()