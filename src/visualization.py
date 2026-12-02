"""viz.py - FLEMMS visualization suite, Figs 1-7 (Figs 1-3 Charlize; Figs 4-7 Sebastian).

Rules baked in
--------------
* Figures READ analysis tables in outputs/tables/*.csv; nothing is recomputed here.
* Every plot function validates its input and raises ValueError on an empty
  DataFrame, missing columns, or rates outside the allowed range.
* True numeric year axis [2008, 2013, 2019, 2024] for line/bump charts (the 5-,
  6-, 5-year gaps are drawn to scale). The heatmap is categorical and says so in
  its footnote.
* The 2019 -> 2024 definition reset (PSA Board Resolution No. 13, s. 2024) is drawn
  as a dashed segment plus a vertical dashed marker; points are never joined across
  it with a solid line. R08 is broken across the missing 2013 wave.
* One shared theme: SEX_COLORS, HIGHLIGHT and the pink palette below are used by
  every figure, so Figs 1-3 and Figs 4-7 cannot drift apart.
* Plot functions return the matplotlib Figure (so a notebook can display it) and
  save a 300 DPI PNG when out_path is given.

Usage:  python src/viz.py --tables outputs/tables --figures outputs/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Shared constants & theme (synced across Figs 1-7)
YEARS, BREAK_SEG, BREAK_X = [2008, 2013, 2019, 2024], (2019, 2024), 2021.5
BREAK_LABEL = "Definition reset\n(PSA Board Res. No. 13, s. 2024)"
BG, INK, MUTED, GREY = "#fff5f9", "#3d1f33", "#7a5a6b", "#c9a9bd"
REGION_DEFAULT, NIR_HIGHLIGHT, GAP_ACCENT = "#8d6e82", "#f0509a", "#b0124f"
SEX_COLORS = {"Male": "#6a1b6e", "Female": "#f0509a", "Both": "#8d6e82"}
HIGHLIGHT = {"R09": "#b0124f", "ARMM": "#ec407a", "R08": "#ff8fb8",
             "CAR": "#4a148c", "NCR": "#a64ca6"}
BBOX = dict(facecolor=BG, edgecolor="none", pad=0.8, alpha=0.85)
SOURCE = "Source: PSA FLEMMS 2008, 2013, 2019, 2024 PUFs. FUNC_RWCC = functional literacy rate, ages 10-64."
R08_NOTE = "R08 not surveyed in 2013 (Typhoon Yolanda); its line is broken."
BREAK_NOTE = ("Dashed segment / vertical line = 2019-2024 definition reset "
              "(PSA Board Resolution No. 13, s. 2024); 2024 values are INDICATIVE.")


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 300,
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
        "xtick.color": INK, "ytick.color": INK, "grid.color": "#e8c4d6",
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
        "legend.frameon": False,
    })


def _validate(df: pd.DataFrame, cols: list[str], name: str, need_geo: bool = False) -> str:
    """Validate non-empty DataFrame and required columns; return geography column if needed."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError(f"{name}: DataFrame is empty or None.")
    geo = ""
    if need_geo:
        geo = next((c for c in ("geography_code", "region_code") if c in df.columns), "")
        if not geo:
            raise ValueError(f"{name}: missing 'geography_code' or 'region_code'.")
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing required columns {missing}.")
    return geo


def _check_bounds(values, lo: float, hi: float, name: str) -> None:
    arr = pd.Series(np.asarray(values, dtype=float)).dropna()
    if ((arr < lo) | (arr > hi)).any():
        raise ValueError(f"{name}: values outside [{lo}, {hi}].")


def _wide(prefix: str) -> list[str]:
    return [f"{prefix}_{y}" for y in YEARS]


def _finish(fig, out_path, extra: list[str] | None = None,
            categorical: bool = False, top: float = 1.0, pad: float = 0.0):
    """Add source/definition footnote, apply layout, and save at 300 DPI."""
    lines = [SOURCE] + (extra or [])
    if categorical:
        lines.append("Columns are survey waves drawn equally spaced; actual gaps are 5, 6 and 5 years.")
    fig.text(0.01, 0.012, "\n".join(lines), ha="left", va="bottom", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=[0, 0.02 + 0.021 * len(lines) + pad, 1, top])
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    return fig


def _ref_line(ax, x: float, text: str, color: str, zorder: int = 4) -> None:
    ax.axvline(x, color=color, ls=(0, (4, 3)), lw=1.35, zorder=zorder)
    ax.text(x, 1.01, text, transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=color)


def _draw_series(ax, years, values, color, lw=2.0, alpha=1.0, ms=5, zorder=2,
                 breaks=(BREAK_SEG,)) -> None:
    """Plot numeric year series without joining across NaNs; dash `breaks`."""
    yrs, vals = np.asarray(years, float), np.asarray(values, float)
    for i in range(len(yrs) - 1):
        if np.isnan(vals[i]) or np.isnan(vals[i + 1]):
            continue
        ls = (0, (4, 3)) if (int(yrs[i]), int(yrs[i + 1])) in breaks else "-"
        ax.plot(yrs[i:i + 2], vals[i:i + 2], color=color, lw=lw, alpha=alpha, ls=ls, zorder=zorder)
    ok = ~np.isnan(vals)
    ax.plot(yrs[ok], vals[ok], ls="none", marker="o", ms=ms, color=color, alpha=alpha, zorder=zorder + 1)


def _break_marker(ax) -> None:
    ax.axvline(BREAK_X, color=MUTED, ls=(0, (2, 3)), lw=1, zorder=0)
    ax.text(BREAK_X, 1.01, BREAK_LABEL, fontsize=7.5, color=MUTED,
            va="bottom", ha="center", transform=ax.get_xaxis_transform())
