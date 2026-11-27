#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared Xenium 8 (ccRCC) v4 gene panels, paths, and analysis constants.

Changes since v3
  * Search SPASEG for segmentation results by method and dataset name for all 16 methods.
  * Use configured locations in PATH_OVERRIDE for ComSeg, Cellist, and DISSECT.
  * Fall back to LEGACY_PATHS when no results are found in the current directory tree.
  * DISPLAY and MCOL cover all 16 methods. Cellpose is labeled Cellpose-SAM.
Run python common.py --check to inspect the inputs and their alignment with ground truth.
"""
import os

X8 = "/data/qiuyijia/dataset/xenium_8"
MORPH = os.path.join(X8, "morphology_focus")
TXF = os.path.join(X8, "_roi_cache", "tx_roi_8664_22001_10000_qv20.parquet")
OUTDIR = os.path.join(X8, "_roi_cache", "case_v4")
# Set GT_TIF to override automatic discovery of *_gt.tif or gt_cells.npy under SPASEG.
GT_TIF = None
GT_LEGACY = "/data/qiuyijia/cellpose/xenium_8_output/xenium_8_gt.tif"

Y0, X0, SZ = 8664, 22001, 10000          # ROI in pixels (0.2125 µm/px).
PX = 0.2125
POINT_GRID = 2500                        # Grid for rasterizing point-based results (0.85 µm per cell).

# Segmentation result paths
SPASEG = "/data/qiuyijia/SpaSegBench/result"
DS_TAGS = ("xenium_8", "xenium8", "ccrcc", "kidney", "renal")
PATH_OVERRIDE = {                         # Directories are searched using the preferred filename patterns.
    "comseg":  "/data/qiuyijia/SpaSegBench/result/comseg/comseg_xenium_8_roi10000",
    "cellist": "/data/qiuyijia/bench/cellist/xenium_8_fixT",       # Rerun with transposed DAPI and the original GEM input.
    "dissect": "/data/qiuyijia/SpaSegBench/result/dissect/xenium_8",                # 2026-10-05 rerun (mask.npy, 10000×10000).
    "cellsam": "/data/qiuyijia/SpaSegBench/result/cellsam/xenium8/xenium_8_cellsam_pred.tif",
    "cellpose3": "/data/qiuyijia/SpaSegBench/result/cellpose3/xenium_8/xenium_8_cellpose3_pred.tif",
    "cellotype": "/data/qiuyijia/SpaSegBench/result/cellotype/xenium8/xenium_8_cellotype_pred.tif",
    "stardist": "/data/qiuyijia/SpaSegBench/result/stardist/xenium8/xenium_8_stardist_pred.tif",
    "mesmer": "/data/qiuyijia/SpaSegBench/result/mesmer/xenium8/xenium_8_mesmer_pred.tif",
    "unseg": "/data/qiuyijia/SpaSegBench/result/unseg/xenium_8/pred_cells.npy",
}
LEGACY_PATHS = {                          # Fallback paths from v3.
    "proseg":     "/data/qiuyijia/SpaSegBench/result/proseg/xenium_8/proseg_segmentation.tif",
    "ucs":        "/data/qiuyijia/SpaSegBench/result/ucs/xenium_8/ucs_segmentation.tif",
    "genesegnet": "/data/qiuyijia/SpaSegBench/result/genesegnet/xenium_8/genesegnet_xenium_8_mask.tif",
    "cellpose":   "/data/qiuyijia/SpaSegBench/result/cellpose/xenium8/xenium_8_cellpose_pred.tif",
    "boms":       "/data/qiuyijia/boms_xenium_8/boms_xenium_8.npz",
    "baysor":     "/data/qiuyijia/baysor/xenium_8_output/segmentation_polygons_2d.json",
    "bering":     "/data/qiuyijia/bering/xenium_8_center10000_output/transcript_assignments.parquet",
}

# Search keywords, exclusion patterns, and preferred filenames per method. Favor masks or labeled transcript tables as appropriate.
TIF = r"\.tiff?$"
METHOD_SPEC = {
    "proseg":     dict(keys=["proseg"], prefer=[r"proseg_segmentation" + TIF, r"segmentation" + TIF,
                                                r"transcript-metadata\.csv(\.gz)?$"]),
    "ucs":        dict(keys=["ucs"], prefer=[r"ucs_segmentation" + TIF, r"segmentation_mask" + TIF]),
    "genesegnet": dict(keys=["genesegnet"],
                       exclude=r"_gt\.|gt_cells",
                       exclude_nonmask=r"dapi|image|img|input|flow|prob|heat|gene_?map",
                       prefer=[r"genesegnet.*mask" + TIF, r"mask" + TIF, r"_seg\.npy$",
                               r"(pred|seg|label)" + TIF, r"mask.*\.npy$"]),
    "comseg":     dict(keys=["comseg"], multi=True,
                       prefer=[r"comseg_labels_native" + TIF, r"spot_assignment\.parquet$",
                               r"spot_assignment\.csv(\.gz)?$"]),
    # Cellist uses a GEM with gem_bin=2 (input/prep_meta.json: 5000×5000, unit_um 0.425).
    # One output unit spans two ROI pixels. diag_cellist.py found near-zero offset without transposing the transcript density map.
    "cellist":    dict(keys=["cellist"], prefer=[r"_Cellist_segmentation\.txt$"], unit_px=2.0),
    "boms":       dict(keys=["boms"], prefer=[r"boms.*\.npz$"]),
    "baysor":     dict(keys=["baysor"], prefer=[r"segmentation_polygons_2d\.json$", r"segmentation\.csv$"]),
    "bering":     dict(keys=["bering"], prefer=[r"transcript_assignments?\.(parquet|csv)$",
                                                r"segmentation_transcripts\.csv$"]),
    "dissect":    dict(keys=["dissect"], prefer=[r"dissect_segmentation" + TIF, r"mask\.npy$", TIF]),
    "cellpose":   dict(keys=["cellpose"], exclude=r"cellpose[_\-]?3|cyto3|_gt\.tif",
                       prefer=[r"cellpose_pred" + TIF, r"pred" + TIF]),
    "cellpose3":  dict(keys=["cellpose3", "cellpose_3", "cellpose-3", "cyto3"], exclude=r"_gt\.tif",
                       prefer=[r"cellpose3_pred" + TIF, r"pred" + TIF]),
    "cellsam":    dict(keys=["cellsam"], exclude=r"_gt\.tif", prefer=[r"cellsam_pred" + TIF, r"pred" + TIF]),
    "mesmer":     dict(keys=["mesmer"], exclude=r"_gt\.tif", prefer=[r"mesmer_pred" + TIF, r"pred" + TIF]),
    "stardist":   dict(keys=["stardist"], exclude=r"_gt\.tif", prefer=[r"stardist_pred" + TIF, r"pred" + TIF]),
    "cellotype":  dict(keys=["cellotype"], exclude=r"_gt\.tif", prefer=[r"cellotype_pred" + TIF, r"pred" + TIF]),
    "unseg":      dict(keys=["unseg"], exclude=r"gt_cells|nuclei", prefer=[r"pred_cells\.npy$", r"pred" + TIF]),
}
METHODS = list(METHOD_SPEC)                # Plotting order.
# Excluded methods are still checked by --check. An earlier Cellist run only aligned cell centers after transposition,
# despite matching transcript density without it. The nuclear image and GEM axes may have differed.
EXCLUDE = set()             # The corrected Cellist run is used. Set {"cellist"} if it fails --check.

ORANGE = "#ED7D31"
BLUE = "#5B9BD5"
GREY = "#D9D9D9"
DISPLAY = {"proseg": "ProSeg", "ucs": "UCS", "genesegnet": "GeneSegNet", "comseg": "ComSeg",
           "cellist": "Cellist", "boms": "BOMS", "baysor": "Baysor", "bering": "Bering",
           "dissect": "DISSECT", "cellpose": "Cellpose-SAM", "cellpose3": "Cellpose-3",
           "cellsam": "CellSAM", "mesmer": "Mesmer", "stardist": "StarDist",
           "cellotype": "CelloType", "unseg": "UNSEG"}
MCOL = {"proseg": "#ED7D31", "ucs": "#5B9BD5", "genesegnet": "#70AD47", "comseg": "#E15759",
        "cellist": "#2CA02C", "boms": "#7030A0", "baysor": "#FFC000", "bering": "#00B0A0",
        "dissect": "#A0522D", "cellpose": "#C00000", "cellpose3": "#FF7F7F", "cellsam": "#1F4E79",
        "mesmer": "#9467BD", "stardist": "#8C8C8C", "cellotype": "#BCBD22", "unseg": "#17BECF"}

# Lineage-specific v4 gene panels
MARK = {
    "T":       ["CD3D", "CD3E", "CD3G", "TRAC", "CD8A"],
    "B":       ["MS4A1", "CD19", "BANK1", "ADAM28", "TCL1A"],
    "Plasma":  ["MZB1", "DERL3", "FKBP11", "DNAAF1", "TNFRSF17"],
    "Myeloid": ["CD163", "CD14", "MS4A6A", "MS4A4A", "MNDA", "VCAN",
                "S100A12", "CD300E", "APOBEC3A", "LILRB2", "MRC1", "VSIG4"],
    "Epi/Tumor": ["KRT8", "KRT18", "KRT7", "MUC1", "EPCAM", "CDH1"],
    "NormalEpi": ["UMOD", "AQP2", "AQP3", "NAT8", "CDH16", "FXYD2", "GATM",
                  "TMEM52B", "SLC4A1", "PPP1R1A", "HMGCS2", "PCP4", "KNG1"],
    "Endo":    ["PECAM1", "VWF", "ACKR1", "RAMP2", "GNG11", "CAVIN2", "CA4",
                "CLEC14A", "EGFL7", "ECSCR", "SOX17", "SOX18"],
    "Stromal": ["PDGFRB", "PDGFRA", "DCN", "LUM", "FBLN1", "OGN", "ASPN",
                "COL5A2", "MYH11", "RERGL", "HIGD1B"],
}
LINEAGES = list(MARK)
CASES = {
    "T":         ("ch0011_cd3e",  "T"),
    "Myeloid":   ("ch0015_cd68",  "Myeloid"),
    "Epi/Tumor": ("ch0030_panck", "Epi/Tumor"),
}
CASE_COLORS = {"T": "#4490A9", "Myeloid": "#5B9BD5", "Epi/Tumor": "#FFC000"}
HILITE = "#ED7D31"

POS_AREA_FRAC = 0.15
MIN_TX = 10
MIN_OWN = 3
ENV_RING = 15.0
os.makedirs(OUTDIR, exist_ok=True)