"""English workbook labels and aliases for earlier benchmark exports."""

SUMMARY_SHEET = "Summary"
IMAGE_SHEET = "Image Segmentation Summary"
LEGACY_SHEETS = {
    SUMMARY_SHEET: "\u6c47\u603b",
    IMAGE_SHEET: "\u56fe\u50cf\u5206\u5272\u65b9\u6cd5\u6c47\u603b",
}

COLUMN_ALIASES = {
    "gt cells": "gt_cells",
    "predicted cells": "pred_cells",
    "gt\u7ec6\u80de\u6570": "gt_cells",
    "\u771f\u5b9e\u7ec6\u80de\u6570": "gt_cells",
    "\u9884\u6d4b\u7ec6\u80de\u6570": "pred_cells",
    "\u50cf\u7d20\u7cbe\u5ea6": "Pixel Accuracy",
    "\u50cf\u7d20\u51c6\u786e\u7387": "Pixel Accuracy",
    "\u8fb9\u754cf1": "Boundary F1",
    "\u8fb9\u754cprecision": "Boundary Precision",
    "\u8fb9\u754crecall": "Boundary Recall",
    "\u8fc7\u5206\u5272(fp)": "over-segmentation (FP)",
    "\u6b20\u5206\u5272(fn)": "under-segmentation (FN)",
}


def resolve_sheet(workbook, name):
    """Prefer the requested sheet and use its legacy alias when available."""
    if name in workbook.sheet_names:
        return name
    legacy = LEGACY_SHEETS.get(name)
    return legacy if legacy is not None and legacy in workbook.sheet_names else name


def canonical_column(name):
    name = str(name).strip()
    return COLUMN_ALIASES.get(name.casefold(), name)


def canonicalize_columns(frame):
    """Normalize known headers, preferring a canonical column when both exist."""
    frame.columns = [str(name).strip() for name in frame.columns]
    columns = set(frame.columns)
    for name in frame.columns:
        canonical = canonical_column(name)
        if canonical == name:
            continue
        if canonical in columns:
            frame[canonical] = frame[canonical].combine_first(frame[name])
            frame.drop(columns=name, inplace=True)
        else:
            frame.rename(columns={name: canonical}, inplace=True)
            columns.add(canonical)
    return frame
