"""Shared code for the thesis result notebooks in this folder.

Run family (one family only, never mixed with older runs)
---------------------------------------------------------
3-hourly, weather year 2013, calibrated 2025 German conventional fleet, German gas
fixed in 2025 only, German renewables fixed, myopic 2025-2030-2035, 27 nodes.

* OPT / "Li-ion only": the endogenous reference ``endo_4h_3h_2025base_fixedgas``
  (2026-09-14 run). European investment is optimised under the CO2 cap. Its 2035
  ``CO2Limit`` shadow price is 308.25 EUR/tCO2.
* All other cases fix the non-German nominal capacities at that reference (static
  fixed non-DE) and price 2035 CO2 at the same 308.25 EUR/tCO2 instead of capping it.
  Li-ion pathways are AC-rated (15/35/55 GW AC output, 4 h, 60/140/220 GWh).

Workflow
--------
``00_extract_and_validate.ipynb`` opens every solved network once, writes all numbers
the figures need to ``data/`` and checks the run family. The figure notebooks
(01-04) read ``data/`` only, so a figure can be restyled without reloading networks.
Figures go to ``figures/`` (vector PDF for LaTeX plus a PNG preview), tables to
``tables/`` (LaTeX ``.tex`` with booktabs rules plus ``.csv``).

The metric definitions are the ones of the verified result notebooks of this run
family (``bess_fixed_nonde_co2_price_2026-09-23``, ``iron_air_fixed_nonde_3h_2026-09-25``,
``caes_rte69_fixed_nonde_3h_2026-09-25`` and the 2026-09-14 reference overview); the
extraction notebook checks that it reproduces their headline numbers.
"""
from __future__ import annotations

import gc
import json
import logging
import os
import re
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="Engine 'cfgrib' loading failed")

# =============================================================================
# Paths and run registry
# =============================================================================
THESIS_DIR = Path(__file__).resolve().parent
# Folder with the solved run directories, i.e. ``<pypsa-de>/cluster-results``. Set the environment
# variable THESIS_RESULTS_DIR when this folder is not located inside it.
RESULTS = Path(os.environ.get("THESIS_RESULTS_DIR", THESIS_DIR.parent)).resolve()
REPO = RESULTS.parent
DATA_DIR = THESIS_DIR / "data"
FIGURE_DIR = THESIS_DIR / "figures"
TABLE_DIR = THESIS_DIR / "tables"
for _directory in (DATA_DIR, FIGURE_DIR, TABLE_DIR, DATA_DIR / "timeseries", DATA_DIR / "balance"):
    _directory.mkdir(parents=True, exist_ok=True)

YEAR = 2035
# Reference CO2Limit shadow price in 2035 = fixed price of every fixed-non-DE run.
CO2_PRICE = 308.2489253762274

REFERENCE_NETWORKS = RESULTS / "endo_4h_3h_2025base_fixedgas_2026-09-14" / "KN2045_Mix_FixedRenewables" / "networks"
BESS_RUN = RESULTS / "bess_fixed_nonde_co2_price_2026-09-23"
IRON_AIR_RUN = RESULTS / "iron_air_fixed_nonde_3h_2026-09-25"
CAES_RUN = RESULTS / "caes_rte69_fixed_nonde_3h_2026-09-25"


def _network(run_dir, scenario, year=YEAR):
    return run_dir / scenario / "networks" / f"base_s_27__none_{year}.nc"


CASES = {
    "OPT": dict(
        path=REFERENCE_NETWORKS / f"base_s_27__none_{YEAR}.nc",
        run="endo_4h_3h_2025base_fixedgas_2026-09-14", branch="base-run-4h-3h-2025-fixed-gas @ 573ba7cb",
        formulation="Endogenous Europe, CO2 cap", li_ion_target_gw=None, ldes=None,
    ),
    "BESS15": dict(
        path=_network(BESS_RUN, "KN2045_Mix_FixedRenewables_BESS_15GW"),
        run="bess_fixed_nonde_co2_price_2026-09-23", branch="bess-fixed-nonde-co2-price @ 4d4e375f",
        formulation="Fixed non-DE, fixed CO2 price", li_ion_target_gw=15.0, ldes=None,
    ),
    "BESS35": dict(
        path=_network(BESS_RUN, "KN2045_Mix_FixedRenewables_BESS_35GW"),
        run="bess_fixed_nonde_co2_price_2026-09-23", branch="bess-fixed-nonde-co2-price @ 4d4e375f",
        formulation="Fixed non-DE, fixed CO2 price", li_ion_target_gw=35.0, ldes=None,
    ),
    "BESS55": dict(
        path=_network(BESS_RUN, "KN2045_Mix_FixedRenewables_BESS_55GW"),
        run="bess_fixed_nonde_co2_price_2026-09-23", branch="bess-fixed-nonde-co2-price @ 4d4e375f",
        formulation="Fixed non-DE, fixed CO2 price", li_ion_target_gw=55.0, ldes=None,
    ),
    "IA": dict(
        path=_network(IRON_AIR_RUN, "KN2045_Mix_FixedRenewables"),
        run="iron_air_fixed_nonde_3h_2026-09-25", branch="iron-air-fixed-nonde-3h-2025base @ c9fd58f5",
        formulation="Fixed non-DE, fixed CO2 price", li_ion_target_gw=None, ldes="Iron-air",
    ),
    "IA15": dict(
        path=_network(IRON_AIR_RUN, "KN2045_Mix_FixedRenewables_BESS_15GW"),
        run="iron_air_fixed_nonde_3h_2026-09-25", branch="iron-air-fixed-nonde-3h-2025base @ c9fd58f5",
        formulation="Fixed non-DE, fixed CO2 price", li_ion_target_gw=15.0, ldes="Iron-air",
    ),
    "IA35": dict(
        path=_network(IRON_AIR_RUN, "KN2045_Mix_FixedRenewables_BESS_35GW"),
        run="iron_air_fixed_nonde_3h_2026-09-25", branch="iron-air-fixed-nonde-3h-2025base @ c9fd58f5",
        formulation="Fixed non-DE, fixed CO2 price", li_ion_target_gw=35.0, ldes="Iron-air",
    ),
    "IA55": dict(
        path=_network(IRON_AIR_RUN, "KN2045_Mix_FixedRenewables_BESS_55GW"),
        run="iron_air_fixed_nonde_3h_2026-09-25", branch="iron-air-fixed-nonde-3h-2025base @ c9fd58f5",
        formulation="Fixed non-DE, fixed CO2 price", li_ion_target_gw=55.0, ldes="Iron-air",
    ),
    "CAES": dict(
        path=_network(CAES_RUN, "KN2045_Mix_FixedRenewables"),
        run="caes_rte69_fixed_nonde_3h_2026-09-25", branch="caes-fixed-nonde-3h-2025base-rte69 @ 45ddc44b",
        formulation="Fixed non-DE, fixed CO2 price", li_ion_target_gw=None, ldes="A-CAES",
    ),
}
REFERENCE_YEARS = {year: REFERENCE_NETWORKS / f"base_s_27__none_{year}.nc" for year in (2025, 2030, 2035)}

# Cases that solve the flexibility decomposition (only the LDES chapter uses it).
FLEXIBILITY_CASES = ["OPT", "IA", "CAES"]
# Illustrative merit-order hour: candidate F "high residual load" of the fixed-CO2-price
# merit-order notebook (median of its 17 eligible snapshots), the hour on the 50Hertz slide.
# 02_bess_pathways.ipynb re-derives it from the cached series and checks it.
MERIT_ORDER_SNAPSHOT = "2013-05-27 21:00"
MERIT_ORDER_CASES = ["BESS15", "BESS35", "BESS55"]

LABELS = {
    "OPT": "OPT", "BESS15": "15 GW", "BESS35": "35 GW", "BESS55": "55 GW",
    "IA": "Iron-air available", "CAES": "A-CAES available",
    "IA15": "15 GW + iron-air", "IA35": "35 GW + iron-air", "IA55": "55 GW + iron-air",
}
LDES_LABELS = {"OPT": "Li-ion only", "IA": "Iron-air available", "CAES": "A-CAES available"}
BESS_CASES = ["BESS15", "BESS35", "BESS55"]
IA_PATHWAY_CASES = ["IA15", "IA35", "IA55"]
LDES_CASES = ["OPT", "IA", "CAES"]

# =============================================================================
# Figure and table style (print, A4, cleanthesis: DIV=12, BCOR=25 mm)
# =============================================================================
TEXT_WIDTH_IN = (210 - 25) * 9 / 12 / 25.4  # 138.75 mm = 5.46 in

INK = "#0b0b0b"
INK_SOFT = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#ffffff"
NEUTRAL_FILL = "#f0efec"

# Scenario colours: the BESS pathway is an ordered quantity -> one blue ramp.
# OPT keeps the dark green of the earlier revenue and system-cost figures.
CASE_COLORS = {
    "BESS15": "#6da7ec", "BESS35": "#256abf", "BESS55": "#0d366b", "OPT": "#0d6f4d",
    "IA": "#eb6834", "CAES": "#4a3aa7",
}
# Technology colours: one palette for the whole thesis. Every figure in which colour means a technology takes
# its colours from here, so a technology keeps its colour from chapter to chapter, and two technologies that
# appear in the same figure never share a colour. A group takes the colour of the technology that dominates it.
# Two colours are used twice, for things that never share a figure: A-CAES / central power-to-heat and
# oil / losses. Figures in which colour means something else keep their own palette: CASE_COLORS (scenarios),
# the weather-year colours of notebooks 05-09, countries, cost components, Germany / Europe, imports / exports,
# and the merit order, which greys out the blocks it does not discuss.
# Li-ion blue, iron-air orange, home-battery green and the gas reds follow the decks; wind follows the German
# convention (Energy-Charts, Agora): onshore light blue, offshore dark blue. Pairs that share a figure were
# checked for OKLab distance in normal and simulated colour-deficient vision.
TECH_COLORS = {
    # Wind and solar
    "Onshore wind": "#86b6ef", "Offshore wind": "#184f95", "Solar PV": "#eda100",
    "Wind": "#86b6ef", "Wind and solar": "#eda100",
    # Thermal
    "Gas CHP": "#a52a29", "Gas OCGT": "#e34948", "Gas CCGT": "#ef8180",
    "Gas-fired": "#a52a29", "Gas-fired generation": "#a52a29",
    "Coal and lignite": "#2b2723", "Coal and other thermal": "#2b2723",
    "Biomass and waste": "#008300", "Biomass and biogas": "#008300", "Hydro and biomass": "#008300",
    "Waste": "#c8b98a", "Oil": "#888784", "Other thermal": "#b9b8b2", "Hydrogen, oil and hydro": "#b9b8b2",
    "Hydro": "#4fb3c9",
    # Storage
    "Utility Li-ion": "#2a78d6", "Home battery": "#1baf7a", "PHS": "#7d6b5d", "Iron-air": "#eb6834",
    "A-CAES": "#4a3aa7", "Other storage": "#7d6b5d", "Home batteries, hydro and PHS": "#7d6b5d",
    # Flexible demand
    "BEV smart charging": "#0f8a91", "Decentral power-to-heat": "#e87ba4", "Central power-to-heat": "#4a3aa7",
    "Power-to-heat": "#e87ba4", "Flexible demand": "#e87ba4", "Electrolysis": "#9c3587",
    # Other balance items
    "Net imports": "#46535b", "Interconnectors": "#46535b", "Cross-border imports": "#46535b",
    "Electricity imports": "#46535b",
    "Electricity demand": "#d8d7d2", "Losses and other": "#888784", "Other": "#b9b8b2",
}
GAS_TECHNOLOGIES = ["Gas CHP", "Gas OCGT", "Gas CCGT"]
RENEWABLE_ORDER = ["Onshore wind", "Offshore wind", "Solar PV"]


# Look of the earlier result notebooks (recessive light axes, no tick marks, DejaVu Sans,
# semibold value labels), scaled to print size: 7 pt text, 8 pt bold panel titles.
CLASSIC_STYLE = {
    "font.sans-serif": ["DejaVu Sans"], "mathtext.fontset": "dejavusans",
    "font.size": 7.0, "axes.titlesize": 8.0, "axes.titlepad": 5.0,
    "axes.labelsize": 7.0, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
    "xtick.major.size": 0.0, "ytick.major.size": 0.0, "xtick.major.pad": 3.0, "ytick.major.pad": 3.0,
    "axes.edgecolor": "#d8d7d2", "grid.color": "#e8e7e2",
    "legend.fontsize": 6.5, "legend.handlelength": 1.2,
    "lines.linewidth": 1.0, "lines.markersize": 3.5, "patch.linewidth": 0.8,
}
# Value labels on bars; apply_style() switches them with the variant.
STYLE = {"value_size": 7.0, "value_weight": "normal", "total_size": 7.5, "total_weight": "bold",
         "best_contrast": False}


def apply_style(variant="print"):
    """Matplotlib settings for figures drawn at final print size.

    ``variant="classic"`` overlays CLASSIC_STYLE, the look of the earlier result notebooks.
    """
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "font.size": 8.0,
        "axes.titlesize": 8.0, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlepad": 4.0,
        "axes.labelsize": 8.0, "axes.labelcolor": INK_SOFT,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "xtick.color": INK_SOFT, "ytick.color": INK_SOFT,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "legend.fontsize": 7.5, "legend.frameon": False,
        "legend.handlelength": 1.4, "legend.columnspacing": 1.2, "legend.handletextpad": 0.5,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.5,
        "lines.linewidth": 1.4, "lines.markersize": 4.0,
        "patch.edgecolor": SURFACE, "patch.force_edgecolor": True, "patch.linewidth": 0.5,
        "text.color": INK,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "figure.dpi": 150, "savefig.dpi": 300,
        "figure.constrained_layout.h_pad": 0.03, "figure.constrained_layout.w_pad": 0.03,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    if variant == "classic":
        mpl.rcParams.update(CLASSIC_STYLE)
        STYLE.update(value_size=6.5, value_weight="semibold", total_size=7.0, total_weight="semibold",
                     best_contrast=True)
    else:
        STYLE.update(value_size=7.0, value_weight="normal", total_size=7.5, total_weight="bold",
                     best_contrast=False)


def new_figure(height_in, ncols=1, nrows=1, width_in=TEXT_WIDTH_IN, **kwargs):
    """Figure at the thesis text width with constrained layout."""
    return plt.subplots(nrows, ncols, figsize=(width_in, height_in), layout="constrained", **kwargs)


def panel_title(ax, letter, text):
    ax.set_title(f"({letter}) {text}", loc="left")


def save_figure(fig, name):
    """Write figures/<name>.pdf (vector, for LaTeX) and figures/<name>.png (300 dpi preview).

    The figure is saved at its drawn size, i.e. the text width, so
    ``\\includegraphics[width=\\textwidth]`` keeps the 8 pt type at 8 pt.
    """
    pdf = FIGURE_DIR / f"{name}.pdf"
    png = FIGURE_DIR / f"{name}.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    return pdf.relative_to(THESIS_DIR).as_posix(), png.relative_to(THESIS_DIR).as_posix()


def legend_handles(labels, colors, kind="patch", **kwargs):
    handles = []
    for label in labels:
        if kind == "patch":
            handles.append(mpl.patches.Patch(facecolor=colors[label], edgecolor="none", label=label))
        else:
            handles.append(mpl.lines.Line2D([], [], color=colors[label], label=label, **kwargs))
    return handles


def readable_text(hex_color):
    """Ink or white, whichever stays legible on a fill."""
    value = str(hex_color).lstrip("#")
    channels = [int(value[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    luminance = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    if STYLE["best_contrast"]:
        # WCAG contrast of ink (relative luminance 0.0033) and of white against the fill; the higher wins,
        # so light reds and pinks get dark labels.
        return INK if (luminance + 0.05) / 0.0533 > 1.05 / (luminance + 0.05) else "white"
    return INK if luminance > 0.42 else "white"


def stacked_bars(ax, frame, colors, segment_fmt="{:,.1f}", total_fmt="{:,.1f}", width=0.62,
                 label_segments=True, min_label_pt=None, total_fontsize=None, side_labels=(),
                 fit_factor=1.35, side_min_share=0.01, side_fmt=None, headroom=1.12):
    """Stacked bars (rows = bars, columns = segments) with measured segment labels.

    A segment is labelled only where the text fits inside it (height >= ``fit_factor`` x font size);
    the bold total sits on top. Columns named in ``side_labels`` that are too thin for an inside label
    get it beside the bar.

    ``side_labels=True`` does this for every column: thin segments of at least ``side_min_share`` of
    the axis height are labelled to the right of their bar (with ``side_fmt``, a format string or a
    callable, default ``segment_fmt``), labels of one bar that would overlap are spread apart with a short leader line,
    and the x-axis is widened if the last bar's labels need room. ``headroom`` is the y-limit as a
    multiple of the tallest bar. ``segment_fmt`` may also be a callable.
    """
    min_label_pt = STYLE["value_size"] if min_label_pt is None else min_label_pt
    total_fontsize = STYLE["total_size"] if total_fontsize is None else total_fontsize
    side_fmt = segment_fmt if side_fmt is None else side_fmt
    side_text = side_fmt if callable(side_fmt) else side_fmt.format
    segment_text = segment_fmt if callable(segment_fmt) else segment_fmt.format
    x = np.arange(len(frame))
    bottom = np.zeros(len(frame))
    for column in frame.columns:
        values = frame[column].to_numpy(dtype=float)
        ax.bar(x, values, bottom=bottom, width=width, color=colors[column], label=column,
               edgecolor=SURFACE, linewidth=0.6)
        bottom += values
    ax.set_xticks(x)
    ax.set_xticklabels(frame.index)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, bottom.max() * headroom if bottom.max() > 0 else 1)
    ax.figure.canvas.draw()
    low, high = ax.get_ylim()
    points_per_unit = ax.get_window_extent().height * 72.0 / ax.figure.dpi / (high - low)
    if label_segments:
        running = np.zeros(len(frame))
        pending = {position: [] for position in range(len(frame))}
        for column in frame.columns:
            values = frame[column].to_numpy(dtype=float)
            for position, (value, base) in enumerate(zip(values, running)):
                if value * points_per_unit >= min_label_pt * fit_factor:
                    ax.text(position, base + value / 2, segment_text(value), ha="center",
                            va="center", fontsize=min_label_pt, fontweight=STYLE["value_weight"],
                            color=readable_text(colors[column]))
                elif side_labels is True and value >= side_min_share * (high - low):
                    pending[position].append((base + value / 2, side_text(value)))
                elif side_labels is not True and column in side_labels and value > 0:
                    ax.annotate(segment_text(value), (position + width / 2, base + value / 2),
                                textcoords="offset points", xytext=(2, 0), ha="left", va="center",
                                fontsize=min_label_pt - 0.5, fontweight=STYLE["value_weight"], color=INK_SOFT)
            running += values
        if side_labels is True:
            _side_labels(ax, pending, width, points_per_unit, min_label_pt - 0.5)
    for position, total in enumerate(bottom):
        ax.annotate(total_fmt.format(total), (position, total), textcoords="offset points",
                    xytext=(0, 2), ha="center", va="bottom", fontsize=total_fontsize,
                    fontweight=STYLE["total_weight"], color=INK)
    return ax


def _side_labels(ax, pending, width, points_per_unit, fontsize, offset_pt=3.0):
    """Value labels to the right of thin bar segments, spread apart so they never overlap.

    ``pending`` maps each bar position to (segment centre, text) pairs. A label moved away from its
    segment centre is tied back to it with a thin leader line.
    """
    gap = fontsize * 1.15 / points_per_unit
    widest_pt = 0.0
    for position, labels in pending.items():
        if not labels:
            continue
        labels = sorted(labels)
        placed = []
        for centre, text in labels:
            placed.append(max(centre, placed[-1] + gap) if placed else centre)
        for (centre, text), y in zip(labels, placed):
            moved = abs(y - centre) * points_per_unit > 0.8
            ax.annotate(text, (position + width / 2, centre), textcoords="offset points",
                        xytext=(offset_pt + (2.0 if moved else 0.0), (y - centre) * points_per_unit),
                        ha="left", va="center", fontsize=fontsize, fontweight=STYLE["value_weight"],
                        color=INK_SOFT,
                        arrowprops=dict(arrowstyle="-", color=INK_MUTED, linewidth=0.4, shrinkA=0.5, shrinkB=0.0)
                        if moved else None)
        if position == len(pending) - 1:
            widest_pt = max(len(text) for _, text in labels) * fontsize * 0.62 + offset_pt + 3.0
    if widest_pt:
        left, right = ax.get_xlim()
        units_per_pt = (right - left) / (ax.get_window_extent().width * 72.0 / ax.figure.dpi)
        ax.set_xlim(left, max(right, len(pending) - 1 + width / 2 + widest_pt * units_per_pt))


def latex_escape(text):
    """Escape LaTeX specials, typeset CO2 with a subscript and numeric minus signs as maths minus."""
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
                    "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
                    "^": r"\textasciicircum{}", "→": r"$\rightarrow$", "−": r"$-$"}
    escaped = "".join(replacements.get(character, character) for character in str(text))
    escaped = re.sub(r"(?<![\w.])-(?=\d)", r"$-$", escaped)
    # Long folder and branch names may break after an underscore.
    escaped = escaped.replace(r"\_", r"\_\allowbreak{}")
    return escaped.replace("CO2", r"CO\textsubscript{2}")


def _split_header(text):
    """Two header lines for long column titles: before a unit/parenthesis, else at the middle space."""
    text = str(text)
    for separator in [" [", " ("]:
        if separator in text:
            position = text.index(separator)
            return [text[:position], text[position + 1:]]
    if len(text) > 12 and " " in text:
        spaces = [i for i, character in enumerate(text) if character == " "]
        position = min(spaces, key=lambda i: abs(i - len(text) / 2))
        return [text[:position], text[position + 1:]]
    return [text]


def _header_cell(text, align):
    lines = [latex_escape(line) for line in _split_header(text)]
    if len(lines) == 1:
        return lines[0]
    # Nested tabular: needs no extra package; the brace keeps "[" from being read as \\[length].
    return rf"\begin{{tabular}}[b]{{@{{}}{align}@{{}}}}{lines[0]}\\{{{lines[1]}}}\end{{tabular}}"


FLEXIBLE_FIRST_COLUMN = r">{\raggedright\arraybackslash}X"


def save_table(frame, name, caption, label, column_format=None, index_name=None, notes=None):
    """Write tables/<name>.tex (booktabs, \\input-ready float) and tables/<name>.csv.

    ``frame`` holds the already formatted strings (or numbers, written with str()).
    Long column titles break into two lines. Tables with long row labels or five or more
    data columns are set as ``tabularx`` at the full text width, with the label column
    wrapping as needed, so they cannot run into the margin. Requires
    ``\\usepackage{booktabs}`` in the thesis preamble (cleanthesis already loads tabularx).
    """
    frame.to_csv(TABLE_DIR / f"{name}.csv", encoding="utf-8")
    if column_format is None:
        column_format = "l" + "r" * len(frame.columns)
    aligns = re.findall(r"p\{[^}]*\}|[lrc]", column_format)[1:]
    labels = [str(label_) for label_ in frame.index if not str(label_).startswith("__rule__")]
    long_labels = max((len(label_) for label_ in labels), default=0) > 30
    flexible = column_format.startswith("l") and (long_labels or len(frame.columns) >= 5)
    if flexible:
        column_format = FLEXIBLE_FIRST_COLUMN + column_format[1:]
    columns = [_header_cell(column, "r" if align == "r" else "l") for column, align in zip(frame.columns, aligns)]
    head = latex_escape(index_name if index_name is not None else (frame.index.name or ""))
    caption = caption.replace("CO2", r"CO\textsubscript{2}")
    environment = "tabularx" if flexible else "tabular"
    width = r"{\linewidth}" if flexible else ""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\footnotesize" if len(frame.columns) >= 6 else r"\small",
    ]
    if len(frame.columns) >= 4:
        lines.append(r"\setlength{\tabcolsep}{4pt}")
    lines += [
        rf"\begin{{{environment}}}{width}{{{column_format}}}",
        r"\toprule",
        " & ".join([head] + columns) + r" \\",
        r"\midrule",
    ]
    for row_label, row in frame.iterrows():
        if isinstance(row_label, str) and row_label.startswith("__rule__"):
            lines.append(r"\midrule")
            continue
        cells = [latex_escape(row_label)] + [latex_escape(value) for value in row.to_numpy()]
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(rf"\end{{{environment}}}")
    if notes:
        lines.append(rf"\par\smallskip\parbox{{\linewidth}}{{\footnotesize {notes}}}")
    lines.append(r"\end{table}")
    path = TABLE_DIR / f"{name}.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path.relative_to(THESIS_DIR).as_posix()


def view(frame):
    """The table as it will be typeset, without the internal rule markers."""
    return frame[~frame.index.astype(str).str.startswith("__rule__")]


def fmt(value, pattern="{:,.1f}", dash_below=None):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "--"
    if dash_below is not None and abs(value) < dash_below:
        return "--"
    text = pattern.format(value)
    # A signed pattern prints an exact zero as "+0"; a reference row reads better as "0".
    return text[1:] if text[:1] in "+-" and float(re.sub(r"[^\d.]", "", text) or 0) == 0 else text


# =============================================================================
# Maps of Germany (proportional pies on the model nodes, optional grid)
# =============================================================================
class GermanyMap:
    """German node regions in ETRS89-LAEA (EPSG:3035).

    Symbols sit at the centroid of each node region (inside the region; the representative
    point if the centroid falls outside). Region centroids are at least 166 km apart, the
    network bus coordinates only 144 km (DE2 4 - DE2 6), which made neighbouring pies collide.
    Corridors are drawn between the same symbol positions, as a topology, not as line routes.
    """

    def __init__(self, nodes=None, max_radius_share=0.085, frame_margin=(0.03, 0.02)):
        import geopandas as gpd

        regions = gpd.read_file(REPO / "resources" / "regions_onshore_base_s_27.geojson").set_index("name")
        self.regions = regions.to_crs(3035)
        self.german = self.regions[self.regions.index.str.startswith("DE")]
        centroids = self.german.geometry.centroid
        representative = self.german.geometry.representative_point()
        inside = [geometry.contains(point) for geometry, point in zip(self.german.geometry, centroids)]
        self.points = centroids.where(inside, representative)
        bounds = self.german.total_bounds
        self.span_x, self.span_y = bounds[2] - bounds[0], bounds[3] - bounds[1]
        self.bounds = bounds
        self.xlim = (bounds[0] - frame_margin[0] * self.span_x, bounds[2] + frame_margin[0] * self.span_x)
        self.ylim = (bounds[1] - frame_margin[1] * self.span_y, bounds[3] + frame_margin[1] * self.span_y)
        self.max_radius = max_radius_share * self.span_x

    @property
    def aspect(self):
        return (self.xlim[1] - self.xlim[0]) / (self.ylim[1] - self.ylim[0])

    def base(self, ax, neighbours=False):
        """German node regions; ``neighbours=True`` also draws the other model regions inside the frame."""
        if neighbours:
            # Simplified to 1 km (invisible at print size), which keeps Scandinavian coastlines out of the PDF.
            others = self.regions[~self.regions.index.str.startswith("DE")].geometry.simplify(1000)
            others.plot(ax=ax, facecolor="#f8f8f6", edgecolor="#d6d5cf", linewidth=0.4, zorder=0)
        self.german.plot(ax=ax, facecolor=NEUTRAL_FILL, edgecolor=AXIS, linewidth=0.4, zorder=1)
        ax.set_xlim(*self.xlim)
        ax.set_ylim(*self.ylim)
        ax.set_aspect("equal")
        ax.set_axis_off()

    def neighbour_anchors(self, nodes, inset=0.035, min_separation=0.075):
        """Drawing position of every non-German node (EPSG:3035).

        A node inside the frame keeps its bus position. A node outside it is placed where the line from
        the centre of Germany to the node crosses the frame (inset by ``inset`` of the span), so its
        interconnectors point in the right direction and end at a labelled anchor. Edge anchors closer
        than ``min_separation`` (share of the larger span) to another anchor slide apart along their edge.
        """
        import geopandas as gpd
        from shapely.geometry import Point

        frame = nodes[~nodes.node.str.startswith("DE")].drop_duplicates("node").set_index("node")
        projected = gpd.GeoSeries([Point(x, y) for x, y in zip(frame.x, frame.y)], index=frame.index,
                                  crs=4326).to_crs(3035)
        x0, x1 = self.xlim[0] + inset * self.span_x, self.xlim[1] - inset * self.span_x
        y0, y1 = self.ylim[0] + inset * self.span_y, self.ylim[1] - inset * self.span_y
        cx, cy = (self.bounds[0] + self.bounds[2]) / 2, (self.bounds[1] + self.bounds[3]) / 2
        rows = {}
        for node, point in projected.items():
            px, py = point.x, point.y
            dx, dy = px - cx, py - cy
            outside = not (x0 <= px <= x1 and y0 <= py <= y1)
            edge = ""
            if outside:
                factors = {edge_name: f for edge_name, f in [
                    ("right", (x1 - cx) / dx if dx > 0 else None), ("left", (x0 - cx) / dx if dx < 0 else None),
                    ("top", (y1 - cy) / dy if dy > 0 else None), ("bottom", (y0 - cy) / dy if dy < 0 else None),
                ] if f is not None}
                edge = min(factors, key=factors.get)
                px, py = cx + factors[edge] * dx, cy + factors[edge] * dy
            rows[node] = {"x": px, "y": py, "country": frame.at[node, "country"], "outside": outside,
                          "edge": edge, "dx": dx, "dy": dy}
        # Slide crowded edge anchors apart along their edge, keeping their order along it.
        separation = min_separation * max(self.span_x, self.span_y)
        names = list(rows)
        for _ in range(100):
            moved = False
            for i, first in enumerate(names):
                for second in names[i + 1:]:
                    a, b = rows[first], rows[second]
                    distance = float(np.hypot(a["x"] - b["x"], a["y"] - b["y"]))
                    movers = [(a, b), (b, a)] if a["outside"] and b["outside"] else (
                        [(a, b)] if a["outside"] else [(b, a)] if b["outside"] else [])
                    if distance >= separation - 1e-6 or not movers:
                        continue
                    step = (separation - distance) / len(movers) + 1.0
                    for mover, other in movers:
                        axis = "x" if mover["edge"] in ("top", "bottom") else "y"
                        delta = mover[axis] - other[axis]
                        if abs(delta) < 1e-6:
                            delta = mover["d" + axis] - other["d" + axis]
                        mover[axis] += step if delta >= 0 else -step
                    moved = True
            if not moved:
                break
        return pd.DataFrame(rows).T

    def cross_border(self, ax, corridors, nodes, scale, width_range=(0.4, 2.6), fontsize=6.0, min_gw=0.2):
        """Interconnectors from each German node symbol to the neighbour's anchor, same line grammar as
        :meth:`corridors`; every neighbour anchor gets a dot and its country code."""
        from matplotlib import patheffects

        anchors = self.neighbour_anchors(nodes)
        frame = corridors[corridors.scope.eq("DE cross-border") & corridors.capacity_gw.ge(min_gw)]
        styles = {"AC": dict(color="#9a9993", linestyle="-"), "DC": dict(color="#4b4a46", linestyle=(0, (2.5, 1.5)))}
        used = set()
        for _, row in frame.iterrows():
            german, other = (row.node_a, row.node_b) if row.node_a.startswith("DE") else (row.node_b, row.node_a)
            if german not in self.points.index or other not in anchors.index:
                continue
            a, b = self.points[german], anchors.loc[other]
            width = width_range[0] + (width_range[1] - width_range[0]) * (
                (row.capacity_gw - scale[0]) / ((scale[1] - scale[0]) or 1.0))
            ax.plot([a.x, b.x], [a.y, b.y], linewidth=max(width, 0.3), solid_capstyle="round", zorder=2,
                    alpha=0.8, **styles[row.kind])
            used.add(other)
        halo = [patheffects.withStroke(linewidth=1.6, foreground=SURFACE)]
        for node in sorted(used):
            anchor = anchors.loc[node]
            ax.plot(anchor.x, anchor.y, marker="o", markersize=2.6, color=INK_SOFT, zorder=4,
                    markeredgecolor=SURFACE, markeredgewidth=0.4)
            # Country code on the side facing away from Germany.
            norm = float(np.hypot(anchor.dx, anchor.dy)) or 1.0
            ux, uy = float(anchor.dx) / norm, float(anchor.dy) / norm
            ax.annotate(anchor.country, (anchor.x, anchor.y), textcoords="offset points",
                        xytext=(6.0 * ux, 5.0 * uy), ha="center", va="center", fontsize=fontsize,
                        color=INK_SOFT, zorder=5, path_effects=halo)
        return anchors.loc[sorted(used)]

    def corridors(self, ax, corridors, width_range=(0.4, 2.6), scale=None, cross_border=False):
        """German transmission corridors between node positions; width proportional to capacity."""
        frame = corridors[corridors.scope.eq("DE internal")] if not cross_border else corridors
        frame = frame[frame.capacity_gw >= 0.2]
        if scale is None:
            scale = (float(frame.capacity_gw.min()), float(frame.capacity_gw.max()))
        styles = {"AC": dict(color="#9a9993", linestyle="-"), "DC": dict(color="#4b4a46", linestyle=(0, (2.5, 1.5)))}
        for _, row in frame.iterrows():
            if row.node_a not in self.points.index or row.node_b not in self.points.index:
                continue
            a, b = self.points[row.node_a], self.points[row.node_b]
            width = width_range[0] + (width_range[1] - width_range[0]) * (
                (row.capacity_gw - scale[0]) / ((scale[1] - scale[0]) or 1.0))
            ax.plot([a.x, b.x], [a.y, b.y], linewidth=width, solid_capstyle="round", zorder=2, alpha=0.8,
                    **styles[row.kind])
        return scale

    def pies(self, ax, values, colors, largest, value_fmt="{:,.0f}", node_labels=True, fontsize=6.5):
        """One pie per node: area proportional to the node total, wedges give the mix."""
        from matplotlib.patches import Wedge
        from matplotlib import patheffects

        halo = [patheffects.withStroke(linewidth=1.6, foreground=SURFACE)]
        for node, total in values.sum(axis=1).items():
            if node not in self.points.index or total <= 1e-6:
                continue
            point = self.points[node]
            radius = self.max_radius * np.sqrt(total / largest)
            start = 90.0
            for technology in values.columns:
                share = float(values.at[node, technology])
                if share <= 0:
                    continue
                extent = 360.0 * share / total
                ax.add_patch(Wedge((point.x, point.y), radius, start - extent, start, facecolor=colors[technology],
                                   edgecolor=SURFACE, linewidth=0.4, zorder=3))
                start -= extent
            ax.annotate(value_fmt.format(total), (point.x, point.y - radius), textcoords="offset points",
                        xytext=(0, -1.5), ha="center", va="top", fontsize=fontsize, color=INK, zorder=4,
                        path_effects=halo)
            if node_labels:
                ax.annotate(node, (point.x, point.y + radius), textcoords="offset points", xytext=(0, 1.0),
                            ha="center", va="bottom", fontsize=fontsize - 0.5, color=INK_SOFT, zorder=4,
                            path_effects=halo)

    def size_legend(self, ax, largest, unit, references=None, fontsize=6.5):
        """Reference circles in the north-west corner of the frame (outside Germany)."""
        if references is None:
            exponent = np.floor(np.log10(largest))
            step = min([1, 2, 5, 10], key=lambda candidate: abs(candidate - largest / 10 ** exponent))
            top = step * 10 ** exponent
            references = [top, top / 4]
        x_left = self.xlim[0] + 0.01 * self.span_x
        y_top = self.ylim[1] - 0.005 * self.span_y
        ax.annotate(f"Node total ({unit})", (x_left, y_top), ha="left", va="top", fontsize=fontsize,
                    color=INK_SOFT, zorder=4)
        big = self.max_radius * np.sqrt(references[0] / largest)
        centre_x = x_left + big
        baseline = y_top - 0.045 * self.span_y - 2 * big
        for reference in references:
            radius = self.max_radius * np.sqrt(reference / largest)
            ax.add_patch(plt.Circle((centre_x, baseline + radius), radius, facecolor="none", edgecolor=INK_MUTED,
                                    linewidth=0.6, zorder=3))
            ax.annotate(f"{reference:,.4g}", (centre_x + big + 0.012 * self.span_x, baseline + 2 * radius),
                        ha="left", va="center", fontsize=fontsize - 0.5, color=INK_SOFT, zorder=4)


# =============================================================================
# Cache readers (used by the figure notebooks)
# =============================================================================
def load(name):
    return pd.read_csv(DATA_DIR / f"{name}.csv")


def load_timeseries(case):
    frame = pd.read_csv(DATA_DIR / "timeseries" / f"{case}.csv", index_col=0, parse_dates=True)
    frame.index.name = "snapshot"
    return frame


def load_balance(case):
    frame = pd.read_csv(DATA_DIR / "balance" / f"{case}.csv", index_col=0, parse_dates=True)
    frame.index.name = "snapshot"
    return frame


def scalar_table(name, value, index="case", columns="technology"):
    """Pivot a cached long table into case x technology."""
    frame = load(name)
    return frame.pivot_table(index=index, columns=columns, values=value, aggfunc="sum")


def bess_power(case, storage=None):
    storage = load("storage") if storage is None else storage
    row = storage[(storage.case == case) & (storage.technology == "Utility Li-ion")]
    return float(row.power_gw.iloc[0])


def dunkelflaute_periods(capacity_factor, threshold=0.06, window_h=48, dt_h=3.0):
    """Periods in which the centred 48 h mean wind + solar capacity factor is below 0.06.

    Definition of Mockert, Grams, Brown and Neumann (2023, Meteorological Applications 30, e2141):
    every time step of a qualifying 48 h window belongs to the Dunkelflaute, so overlapping windows
    merge into one period and the shortest period is 48 h. (The 2026-09-25/26 notebooks used 0.10.)
    """
    steps = int(window_h / dt_h)
    rolling = capacity_factor.rolling(steps, center=True, min_periods=steps).mean()
    flag = pd.Series(False, index=capacity_factor.index)
    for stamp in rolling.index[rolling < threshold]:
        position = capacity_factor.index.get_loc(stamp)
        flag.iloc[max(0, position - steps // 2): position + steps // 2] = True
    groups = (flag != flag.shift()).cumsum()[flag]
    return [(block.index[0], block.index[-1] + pd.Timedelta(hours=dt_h)) for _, block in flag[flag].groupby(groups)]


# =============================================================================
# Network helpers
# =============================================================================
ELECTRIC_BUS_CARRIERS = {"AC", "low voltage"}
CO2_ATMOSPHERE = "co2 atmosphere"

STORAGE_TECHS = {
    "Utility Li-ion": ("battery", "battery charger", "battery discharger"),
    "Home battery": ("home battery", "home battery charger", "home battery discharger"),
    "Iron-air": ("iron-air", "iron-air charger", "iron-air discharger"),
    "A-CAES": ("aCAES RESC continuous", "aCAES RESC continuous charge", "aCAES RESC continuous discharge"),
}
# Store energy per MW of discharge-link power of new storage (fixed durations only).
REVENUE_DURATION_H = {"Utility Li-ion": 4.0, "Iron-air": 100.0}

RENEWABLE_GROUPS = {
    "Onshore wind": ["onwind"],
    "Offshore wind": ["offwind-ac", "offwind-dc", "offwind-float"],
    "Solar PV": ["solar", "solar-hsat", "solar rooftop"],
}
THERMAL_GROUPS = {
    "Gas CHP": ["urban central gas CHP", "urban central gas CHP CC"],
    "Gas OCGT": ["OCGT"],
    "Gas CCGT": ["CCGT"],
    "Hydrogen power": ["H2 CCGT", "H2 OCGT", "H2 Fuel Cell", "urban central H2 CHP",
                       "H2 retrofit OCGT", "H2 retrofit CCGT"],
    "Coal and lignite": ["urban central coal CHP", "urban central lignite CHP", "coal", "lignite"],
    "Biomass and biogas": ["urban central solid biomass CHP", "urban central solid biomass CHP CC",
                           "solid biomass", "biogas"],
    "Oil": ["oil", "urban central oil CHP"],
    "Waste": ["waste CHP", "waste CHP CC"],
}
THERMAL_CARRIERS = sorted({carrier for carriers in THERMAL_GROUPS.values() for carrier in carriers})


def nominal(frame, attr):
    opt = f"{attr}_opt"
    return frame[opt].fillna(frame[attr]) if opt in frame.columns else frame[attr]


def weights(n):
    if "objective" in n.snapshot_weightings:
        return n.snapshot_weightings.objective.reindex(n.snapshots).fillna(1.0)
    return pd.Series(1.0, index=n.snapshots)


def snapshot_times(n):
    return pd.DatetimeIndex(n.snapshots.get_level_values(-1) if isinstance(n.snapshots, pd.MultiIndex)
                            else n.snapshots)


def time_series(container, attr, columns, n, static=None):
    source = getattr(container, attr, pd.DataFrame(index=n.snapshots))
    result = source.reindex(index=n.snapshots, columns=columns)
    if static is not None:
        for column in columns:
            if column not in source.columns:
                result[column] = static.loc[column]
    return result.fillna(0.0)


def bus_country(n, buses):
    buses = pd.Series(buses)
    mapped = buses.map(n.buses.country).fillna("")
    return mapped.where(mapped.ne(""), buses.astype(str).str[:2])


def de_bus_mask(n, buses):
    return bus_country(n, buses).eq("DE").to_numpy()


def de_component_mask(n, frame, bus_column="bus"):
    return (pd.Series(de_bus_mask(n, frame[bus_column]), index=frame.index)
            | frame.index.to_series().str.startswith("DE"))


def de_link_mask(n, index):
    links = n.links.loc[index]
    mask = links.index.to_series().str.startswith("DE")
    for column in [c for c in links.columns if c.startswith("bus")]:
        mask |= pd.Series(de_bus_mask(n, links[column]), index=links.index)
    return mask.to_numpy()


def scope_mask(n, buses, scope):
    countries = bus_country(n, buses)
    if scope == "DE":
        return countries.eq("DE").to_numpy()
    if scope == "non-DE":
        return countries.ne("DE").to_numpy()
    return np.ones(len(countries), dtype=bool)


def weighted_sum(frame, n):
    if frame.empty:
        return 0.0
    return float(frame.mul(weights(n), axis=0).sum().sum())


def electric_ports(n, link, country="DE"):
    ports = []
    for port in range(1, 5):
        bus = link.get(f"bus{port}", "")
        if not isinstance(bus, str) or bus not in n.buses.index:
            continue
        if country and n.buses.at[bus, "country"] != country:
            continue
        if n.buses.at[bus, "carrier"] not in ELECTRIC_BUS_CARRIERS:
            continue
        efficiency = float(link.get("efficiency" if port == 1 else f"efficiency{port}", 0.0) or 0.0)
        if efficiency > 0:
            ports.append((port, efficiency))
    return ports


def link_flow_series(n, index, direction, country="DE"):
    """Per-snapshot MW that links withdraw from ("input") or deliver to ("output") electric buses."""
    total = pd.Series(0.0, index=n.snapshots)
    ports = range(5) if direction == "input" else range(1, 5)
    for asset in index:
        row = n.links.loc[asset]
        for port in ports:
            bus = row.get(f"bus{port}", "")
            if not isinstance(bus, str) or bus not in n.buses.index:
                continue
            if country and n.buses.at[bus, "country"] != country:
                continue
            if n.buses.at[bus, "carrier"] not in ELECTRIC_BUS_CARRIERS:
                continue
            dynamic = getattr(n.links_t, f"p{port}", pd.DataFrame(index=n.snapshots))
            if asset not in dynamic:
                continue
            flow = dynamic[asset].reindex(n.snapshots).fillna(0.0)
            total += flow.clip(lower=0.0) if direction == "input" else -flow.clip(upper=0.0)
    return total


def node_of(name):
    """German cluster node of a component, from its name ('DE2 3 ...' -> 'DE2 3')."""
    match = re.match(r"^(DE\d+ \d+)", str(name))
    return match.group(1) if match else None


# =============================================================================
# Metrics of one solved network
# =============================================================================
def storage_indices(n, technology, scope="DE"):
    store_carrier, charger_carrier, discharger_carrier = STORAGE_TECHS[technology]
    stores = n.stores.index[n.stores.carrier.eq(store_carrier)]
    chargers = n.links.index[n.links.carrier.eq(charger_carrier)]
    dischargers = n.links.index[n.links.carrier.eq(discharger_carrier)]
    if scope == "DE":
        stores = stores[de_component_mask(n, n.stores.loc[stores]).to_numpy()]
        chargers = chargers[de_link_mask(n, chargers)]
        dischargers = dischargers[de_link_mask(n, dischargers)]
    elif scope == "non-DE":
        stores = stores[~de_component_mask(n, n.stores.loc[stores]).to_numpy()]
        chargers = chargers[~de_link_mask(n, chargers)]
        dischargers = dischargers[~de_link_mask(n, dischargers)]
    return stores, chargers, dischargers


def storage_metrics(n, technology, scope="DE"):
    """Power, energy and operation of one storage fleet.

    Power is the AC output rating (discharger p_nom x efficiency), the basis of the
    pathway targets. Energy is the AC-equivalent rated energy: internal Store energy
    x fleet discharge efficiency (sum(eta x p_nom) / sum(p_nom)).
    """
    stores, chargers, dischargers = storage_indices(n, technology, scope)
    store_energy = float(nominal(n.stores.loc[stores], "e_nom").sum()) / 1e3 if len(stores) else 0.0
    link_power = float(nominal(n.links.loc[dischargers], "p_nom").sum()) / 1e3 if len(dischargers) else 0.0
    ac_power = float((nominal(n.links.loc[dischargers], "p_nom")
                      * n.links.loc[dischargers, "efficiency"]).sum()) / 1e3 if len(dischargers) else 0.0
    fleet_efficiency = ac_power / link_power if link_power else np.nan
    energy = store_energy * fleet_efficiency if link_power else 0.0
    country = "DE" if scope == "DE" else None
    charge_twh = float((link_flow_series(n, chargers, "input", country) * weights(n)).sum()) / 1e6
    discharge_twh = float((link_flow_series(n, dischargers, "output", country) * weights(n)).sum()) / 1e6
    return {
        "technology": technology, "scope": scope,
        "power_gw": ac_power, "link_power_gw": link_power, "fleet_efficiency": fleet_efficiency,
        "energy_gwh": energy, "store_energy_gwh": store_energy,
        "duration_h": store_energy / link_power if link_power else np.nan,
        "charge_twh": charge_twh, "discharge_twh": discharge_twh, "loss_twh": charge_twh - discharge_twh,
        "equivalent_cycles": discharge_twh * 1e3 / energy if energy else np.nan,
        "full_load_hours": discharge_twh * 1e3 / ac_power if ac_power else np.nan,
    }


def phs_metrics(n):
    """German pumped hydro. A StorageUnit's p_nom is already the power at the bus; its
    state of charge is limited to p_nom x max_hours, so deliverable energy is that times
    the dispatch efficiency."""
    units = n.storage_units[n.storage_units.carrier.eq("PHS")]
    units = units[de_component_mask(n, units).to_numpy()]
    power = float(nominal(units, "p_nom").sum()) / 1e3
    energy = float((nominal(units, "p_nom") * units.max_hours * units.efficiency_dispatch).sum()) / 1e3
    dispatch = n.storage_units_t.p_dispatch.reindex(index=n.snapshots, columns=units.index).fillna(0.0)
    discharge = float(dispatch.mul(weights(n), axis=0).sum().sum()) / 1e6
    return {"technology": "PHS", "scope": "DE", "power_gw": power, "energy_gwh": energy,
            "discharge_twh": discharge}


def storage_series(n, technology):
    """German AC charging, AC discharging and internal state of charge per snapshot."""
    stores, chargers, dischargers = storage_indices(n, technology, "DE")
    charge = link_flow_series(n, chargers, "input") / 1e3
    discharge = link_flow_series(n, dischargers, "output") / 1e3
    soc = n.stores_t.e.reindex(index=n.snapshots, columns=stores).fillna(0.0).sum(axis=1) / 1e3
    capacity = float(nominal(n.stores.loc[stores], "e_nom").sum()) / 1e3 if len(stores) else 0.0
    return charge, discharge, soc, capacity


def thermal_metrics(n):
    """German electrical output capacity, generation and fuel input by thermal group."""
    rows = []
    w = weights(n)
    links = n.links[n.links.carrier.isin(THERMAL_CARRIERS)]
    for asset, row in links.iterrows():
        ports = electric_ports(n, row, "DE")
        if not ports:
            continue
        p_nom = float(nominal(n.links.loc[[asset]], "p_nom").iloc[0])
        generation = 0.0
        for port, _ in ports:
            dynamic = getattr(n.links_t, f"p{port}", pd.DataFrame(index=n.snapshots))
            if asset in dynamic:
                generation += float((-dynamic[asset].clip(upper=0.0) * w).sum()) / 1e6
        p0 = n.links_t.p0[asset] if asset in n.links_t.p0 else pd.Series(0.0, index=n.snapshots)
        rows.append({
            "technology": next(group for group, carriers in THERMAL_GROUPS.items() if row.carrier in carriers),
            "capacity_gw": p_nom * sum(efficiency for _, efficiency in ports) / 1e3,
            "generation_twh": generation,
            "fuel_input_twh": float((p0.clip(lower=0.0) * w).sum()) / 1e6,
        })
    return pd.DataFrame(rows).groupby("technology", as_index=False).sum()


def gas_dispatch_profile(n):
    """German electrical output of the three gas groups per snapshot [GW]."""
    result = pd.DataFrame(0.0, index=n.snapshots, columns=GAS_TECHNOLOGIES)
    links = n.links[n.links.carrier.isin(THERMAL_CARRIERS)]
    for asset, row in links.iterrows():
        technology = next((group for group in GAS_TECHNOLOGIES if row.carrier in THERMAL_GROUPS[group]), None)
        if technology is None:
            continue
        for port, _ in electric_ports(n, row, "DE"):
            dynamic = getattr(n.links_t, f"p{port}", pd.DataFrame(index=n.snapshots))
            if asset in dynamic:
                result[technology] += -dynamic[asset].clip(upper=0.0) / 1e3
    return result


def conversion_metrics(n):
    groups = {
        "Electrolysis": ["H2 Electrolysis"],
        "Heat pumps": [c for c in n.links.carrier.unique() if "heat pump" in str(c).lower()],
        "Resistive heating": [c for c in n.links.carrier.unique() if "resistive heater" in str(c).lower()],
    }
    rows = []
    for technology, carriers in groups.items():
        index = n.links.index[n.links.carrier.isin(carriers)]
        index = index[de_link_mask(n, index)]
        rows.append({
            "technology": technology,
            "capacity_gw": float(nominal(n.links.loc[index], "p_nom").sum()) / 1e3,
            "consumption_twh": float((link_flow_series(n, index, "input") * weights(n)).sum()) / 1e6,
        })
    return rows


def german_wholesale_price(n):
    """Load-weighted German wholesale reference price per snapshot.

    Demand stays at the German load buses. Each low-voltage load bus is mapped through
    its electricity-distribution-grid Link to the upstream AC bus, whose marginal price
    is the wholesale price that demand faces.
    """
    loads = n.loads
    load_bus_carrier = loads.bus.map(n.buses.carrier)
    index = loads.index[de_component_mask(n, loads).to_numpy()
                        & load_bus_carrier.isin(ELECTRIC_BUS_CARRIERS).to_numpy()]
    demand = time_series(n.loads_t, "p_set", index, n, loads.loc[index, "p_set"]).clip(lower=0.0)
    demand_by_bus = demand.T.groupby(loads.loc[index, "bus"]).sum().T
    upstream_ac = {}
    for _, link in n.links[n.links.carrier.eq("electricity distribution grid")].iterrows():
        if link.bus0 not in n.buses.index or link.bus1 not in n.buses.index:
            continue
        carrier0, carrier1 = n.buses.at[link.bus0, "carrier"], n.buses.at[link.bus1, "carrier"]
        if carrier0 == "AC" and carrier1 == "low voltage":
            upstream_ac[link.bus1] = link.bus0
        elif carrier1 == "AC" and carrier0 == "low voltage":
            upstream_ac[link.bus0] = link.bus1
    wholesale_bus = {}
    for bus in demand_by_bus.columns:
        carrier = n.buses.at[bus, "carrier"]
        if carrier == "AC":
            wholesale_bus[bus] = bus
        elif carrier == "low voltage" and bus in upstream_ac:
            wholesale_bus[bus] = upstream_ac[bus]
        else:
            raise ValueError(f"No upstream AC bus for German load bus {bus!r}.")
    prices = pd.DataFrame({bus: n.buses_t.marginal_price[wholesale_bus[bus]] for bus in demand_by_bus.columns},
                          index=n.snapshots)
    hourly_demand = demand_by_bus.sum(axis=1)
    reference_price = (demand_by_bus * prices).sum(axis=1).div(hourly_demand.replace(0.0, np.nan)).fillna(0.0)
    return reference_price, hourly_demand, demand


def weighted_quantile(series, hour_weights, quantile):
    values = series.to_numpy(dtype=float)
    sample_weights = hour_weights.reindex(series.index).to_numpy(dtype=float)
    order = np.argsort(values)
    values, sample_weights = values[order], sample_weights[order]
    positions = np.cumsum(sample_weights) - 0.5 * sample_weights
    return float(np.interp(quantile * sample_weights.sum(), positions, values))


def top_hours_average(series, hour_weights, requested_hours=100.0):
    ordered = pd.DataFrame({"price": series, "hours": hour_weights}).sort_values("price", ascending=False)
    remaining, weighted_total, used_hours = requested_hours, 0.0, 0.0
    for row in ordered.itertuples(index=False):
        take = min(float(row.hours), remaining)
        weighted_total += float(row.price) * take
        used_hours += take
        remaining -= take
        if remaining <= 1e-9:
            break
    return weighted_total / used_hours if used_hours else np.nan


def price_metrics(n):
    reference_price, hourly_demand, demand = german_wholesale_price(n)
    w = weights(n)
    dates = snapshot_times(n)
    daily = pd.Series(reference_price.to_numpy(), index=dates).groupby(dates.normalize()).agg(
        lambda values: values.max() - values.min())
    energy = weighted_sum(demand, n)
    expenditure = float((reference_price * hourly_demand * w).sum())
    metrics = {
        "load_weighted_price_eur_mwh": expenditure / energy,
        "time_weighted_price_eur_mwh": float((reference_price * w).sum() / w.sum()),
        "price_std_eur_mwh": float(reference_price.std()),
        "daily_spread_eur_mwh": float(daily.mean()),
        "negative_price_hours": float(w[reference_price < 0].sum()),
        "hours_below_1_eur_mwh": float(w[reference_price < 1].sum()),
        "hours_above_200_eur_mwh": float(w[reference_price > 200].sum()),
        "hours_above_300_eur_mwh": float(w[reference_price > 300].sum()),
        "hours_above_500_eur_mwh": float(w[reference_price > 500].sum()),
        "price_p95_eur_mwh": weighted_quantile(reference_price, w, 0.95),
        "price_p99_eur_mwh": weighted_quantile(reference_price, w, 0.99),
        "top_100_hours_average_eur_mwh": top_hours_average(reference_price, w, 100.0),
        "max_price_eur_mwh": float(reference_price.max()),
        "german_demand_twh": energy / 1e6,
    }
    return metrics, reference_price, hourly_demand


def renewable_metrics(n, time_weighted_price):
    rows = []
    w = weights(n)
    for technology, carriers in RENEWABLE_GROUPS.items():
        index = n.generators.index[n.generators.carrier.isin(carriers)]
        index = index[de_component_mask(n, n.generators.loc[index]).to_numpy()]
        dispatch = time_series(n.generators_t, "p", index, n)
        static_pu = n.generators.loc[index, "p_max_pu"]
        p_max_pu = time_series(n.generators_t, "p_max_pu", index, n, static_pu)
        available = p_max_pu.mul(nominal(n.generators.loc[index], "p_nom"), axis=1)
        generation = weighted_sum(dispatch, n)
        potential = weighted_sum(available, n)
        curtailed = weighted_sum((available - dispatch).clip(lower=0.0), n)
        prices = pd.DataFrame({a: n.buses_t.marginal_price[n.generators.at[a, "bus"]] for a in index},
                              index=n.snapshots)
        market_value = float((dispatch * prices).mul(w, axis=0).sum().sum() / generation) if generation else np.nan
        rows.append({
            "technology": technology,
            "capacity_gw": float(nominal(n.generators.loc[index], "p_nom").sum()) / 1e3,
            "generation_twh": generation / 1e6, "available_twh": potential / 1e6,
            "curtailment_twh": curtailed / 1e6,
            "curtailment_rate_pct": 100 * curtailed / potential if potential else np.nan,
            "market_value_eur_mwh": market_value,
            "market_value_factor": market_value / time_weighted_price if time_weighted_price else np.nan,
        })
    return rows


def renewable_series(n):
    """German wind and solar availability (p_max_pu x p_nom), generation and curtailment [GW]."""
    out = pd.DataFrame(index=n.snapshots)
    capacity_total = 0.0
    available_total = pd.Series(0.0, index=n.snapshots)
    for label, technologies in [("wind", ["Onshore wind", "Offshore wind"]), ("solar", ["Solar PV"])]:
        carriers = [c for technology in technologies for c in RENEWABLE_GROUPS[technology]]
        index = n.generators.index[n.generators.carrier.isin(carriers)]
        index = index[de_component_mask(n, n.generators.loc[index]).to_numpy()]
        p_max_pu = time_series(n.generators_t, "p_max_pu", index, n, n.generators.loc[index, "p_max_pu"])
        available = p_max_pu.mul(nominal(n.generators.loc[index], "p_nom"), axis=1).sum(axis=1)
        dispatch = time_series(n.generators_t, "p", index, n).sum(axis=1)
        out[f"{label}_available_gw"] = available / 1e3
        out[f"{label}_generation_gw"] = dispatch / 1e3
        capacity_total += float(nominal(n.generators.loc[index], "p_nom").sum())
        available_total += available
    out["curtailment_gw"] = (out.wind_available_gw + out.solar_available_gw
                             - out.wind_generation_gw - out.solar_generation_gw).clip(lower=0.0)
    out["vre_capacity_factor"] = available_total / capacity_total
    return out


def trade_series(n):
    """German-terminal cross-border flows per snapshot, valued at the German node price."""
    imports = pd.Series(0.0, index=n.snapshots)
    exports = pd.Series(0.0, index=n.snapshots)
    import_cost = pd.Series(0.0, index=n.snapshots)
    export_revenue = pd.Series(0.0, index=n.snapshots)
    by_neighbour = {}
    for frame, dynamic in [(n.lines, n.lines_t), (n.links[n.links.carrier.eq("DC")], n.links_t)]:
        if frame.empty:
            continue
        country0 = bus_country(n, frame.bus0).set_axis(frame.index)
        country1 = bus_country(n, frame.bus1).set_axis(frame.index)
        cross = frame.index[(country0.eq("DE") & country1.ne("DE")) | (country1.eq("DE") & country0.ne("DE"))]
        for asset in cross:
            if country0.at[asset] == "DE":
                port, bus, neighbour = "p0", frame.at[asset, "bus0"], country1.at[asset]
            else:
                port, bus, neighbour = "p1", frame.at[asset, "bus1"], country0.at[asset]
            series = getattr(dynamic, port, pd.DataFrame(index=n.snapshots))
            if asset not in series:
                continue
            terminal = series[asset].reindex(n.snapshots).fillna(0.0)
            price = n.buses_t.marginal_price[bus].reindex(n.snapshots).fillna(0.0)
            imported, exported = (-terminal).clip(lower=0.0), terminal.clip(lower=0.0)
            imports += imported
            exports += exported
            import_cost += imported * price
            export_revenue += exported * price
            entry = by_neighbour.setdefault(neighbour, {"imports": 0.0, "exports": 0.0,
                                                        "import_cost": 0.0, "export_revenue": 0.0})
            entry["imports"] = entry["imports"] + imported
            entry["exports"] = entry["exports"] + exported
            entry["import_cost"] = entry["import_cost"] + imported * price
            entry["export_revenue"] = entry["export_revenue"] + exported * price
    series = pd.DataFrame({"imports_mw": imports, "exports_mw": exports, "net_imports_mw": imports - exports,
                           "import_cost_eur_h": import_cost, "export_revenue_eur_h": export_revenue})
    return series, by_neighbour


def trade_metrics(n):
    series, by_neighbour = trade_series(n)
    w = weights(n)
    gross_import = float((series.imports_mw * w).sum()) / 1e6
    gross_export = float((series.exports_mw * w).sum()) / 1e6
    import_expenditure = float((series.import_cost_eur_h * w).sum()) / 1e9
    export_revenue = float((series.export_revenue_eur_h * w).sum()) / 1e9
    metrics = {
        "gross_import_twh": gross_import, "gross_export_twh": gross_export,
        "net_import_twh": gross_import - gross_export,
        "import_expenditure_bn_eur": import_expenditure, "export_revenue_bn_eur": export_revenue,
        "net_trade_expenditure_bn_eur": import_expenditure - export_revenue,
        "average_import_price_eur_mwh": import_expenditure * 1e3 / gross_import if gross_import else np.nan,
        "average_export_price_eur_mwh": export_revenue * 1e3 / gross_export if gross_export else np.nan,
    }
    rows = []
    for neighbour, entry in sorted(by_neighbour.items()):
        imports = float((entry["imports"] * w).sum()) / 1e6
        exports = float((entry["exports"] * w).sum()) / 1e6
        rows.append({"neighbour": neighbour, "imports_twh": imports, "exports_twh": exports,
                     "net_imports_twh": imports - exports,
                     "import_cost_bn_eur": float((entry["import_cost"] * w).sum()) / 1e9,
                     "export_revenue_bn_eur": float((entry["export_revenue"] * w).sum()) / 1e9})
    return metrics, series, rows


def national_import_limit(n):
    """Annual German import cap (Electricity_import_limit-DE), on its own constraint definition."""
    w = weights(n)
    lines = n.lines
    dc = n.links[n.links.carrier.eq("DC")]
    s = (n.lines_t.p0[lines.index] - n.lines_t.p1[lines.index]) / 2
    q = n.links_t.p0[dc.index]
    home0, home1 = lines.bus0.str[:2].eq("DE"), lines.bus1.str[:2].eq("DE")
    incoming_lines, outgoing_lines = lines.index[~home0 & home1], lines.index[home0 & ~home1]
    link0, link1 = dc.bus0.str[:2].eq("DE"), dc.bus1.str[:2].eq("DE")
    incoming_links, outgoing_links = dc.index[~link0 & link1], dc.index[link0 & ~link1]
    net = (s[incoming_lines].sum(axis=1) - s[outgoing_lines].sum(axis=1)
           + q[incoming_links].sum(axis=1) - q[outgoing_links].sum(axis=1))
    name = "Electricity_import_limit-DE"
    cap = n.global_constraints.loc[name] if name in n.global_constraints.index else None
    lhs = float((net * w).sum()) / 1e6
    limit = float(cap.constant) / 1e6 if cap is not None else np.nan
    return {
        "import_cap_lhs_twh": lhs, "import_cap_twh": limit,
        "import_cap_shadow_eur_mwh": -float(cap.mu) if cap is not None else np.nan,
        "import_cap_binding": bool(cap is not None and lhs >= limit - 0.01),
    }


def component_frame(n, component):
    return {"Generator": n.generators, "Link": n.links, "Store": n.stores, "StorageUnit": n.storage_units,
            "Line": n.lines, "Transformer": n.transformers}[component]


def german_domestic_asset(n, component, name):
    frame = component_frame(n, component)
    if name not in frame.index:
        return False
    row = frame.loc[name]
    if component in {"Generator", "Store", "StorageUnit"}:
        return bool(de_bus_mask(n, pd.Series([row.bus]))[0] or str(name).startswith("DE"))
    buses = [row.get(c, "") for c in frame.columns if c.startswith("bus")]
    buses = [b for b in buses if isinstance(b, str) and b in n.buses.index]
    countries = {str(n.buses.at[b, "country"]) for b in buses if str(n.buses.at[b, "country"])}
    has_de = "DE" in countries or str(name).startswith("DE")
    return bool(has_de and not (countries - {"DE"}))


def map_cost_category(component, carrier, kind):
    text = str(carrier).lower()
    if kind == "opex":
        if "unserved" in text or "demand shedding" in text:
            # Weather-year runs: penalty for final demand left unserved (missing service, 100,000 EUR/MWh):
            # non-German heat in the controlled runs, any final demand in the dispatch runs. Kept apart from
            # the resource cost, like the CO2 payments.
            return "Unserved heat penalty"
        if any(token in text for token in ["gas primary", "oil primary", "coal", "lignite"]):
            return "Fossil fuel OPEX"
        if any(token in text for token in ["biogas", "biomass", "bioliquid"]):
            return "Biomass and renewable fuel OPEX"
        return "Other variable OPEX"
    if "iron-air" in text:
        return "Iron-air CAPEX"
    if "acaes" in text:
        return "A-CAES CAPEX"
    if "battery" in text and "home" not in text and "ev" not in text and "bev" not in text:
        return "Utility BESS CAPEX"
    if "home battery" in text:
        return "Home-battery CAPEX"
    if "bev" in text or "ev battery" in text:
        return "BEV charging and storage CAPEX"
    if any(token in text for token in ["onshore wind", "offshore wind", "onwind", "offwind", "solar",
                                       "run of river", "ror"]):
        return "Renewables CAPEX"
    if any(token in text for token in ["h2 ocgt", "h2 ccgt", "h2 chp", "fuel cell"]):
        return "Hydrogen-fired generation CAPEX"
    if any(token in text for token in ["combined-cycle", "open-cycle", "ocgt", "ccgt", "gas chp"]):
        return "Natural-gas power and CHP CAPEX"
    if "heat pump" in text:
        return "Heat-pump CAPEX"
    if "resistive" in text or "boiler" in text:
        return "Boiler and resistive-heating CAPEX"
    if "water tank" in text or "water pit" in text:
        return "Thermal-storage CAPEX"
    if any(token in text for token in ["h2", "electrolysis", "sabatier", "methanol", "fischer", "smr"]):
        return "Hydrogen production, storage and PtX CAPEX"
    if component in {"Line", "Transformer"} or text in {"ac", "dc"} or "distribution grid" in text:
        return "Grid CAPEX"
    if any(token in text for token in ["biogas", "biomass", "solid biomass", "waste"]):
        return "Biomass, biogas and waste CAPEX"
    if any(token in text for token in ["co2", "process emissions", "dac", "sequest"]):
        return "Carbon-management CAPEX"
    if component == "StorageUnit" and (text == "phs" or "hydro" in text):
        return "Hydro and pumped-storage CAPEX"
    if any(token in text for token in ["coal chp", "lignite chp", "oil chp"]):
        return "Coal, lignite and oil generation CAPEX"
    return "Other CAPEX"


def co2_policy(n):
    """Fixed price (pathway runs) or CO2Limit shadow price (capped reference)."""
    glcs = n.global_constraints
    caps = glcs.index[glcs.index.isin(["CO2Limit"]) | glcs.index.str.startswith("co2_limit-")
                      | glcs.type.eq("co2_atmosphere")]
    fixed = n.meta.get("fixed_co2_price")
    if fixed:
        return {"co2_policy": "fixed price", "co2_price_eur_per_tco2": float(fixed["price_eur_per_tco2"]),
                "emission_caps": len(caps)}
    constraint = glcs.loc["CO2Limit"]
    return {"co2_policy": "cap (shadow price)", "co2_price_eur_per_tco2": -float(constraint["mu"]),
            "emission_caps": len(caps)}


def co2_emissions(n):
    """tCO2/a each Link releases into the atmosphere, attributed by node prefix."""
    w = n.snapshot_weightings.stores.reindex(n.snapshots).fillna(1.0)
    rows = []
    for column in [c for c in n.links.columns if c.startswith("bus") and c[3:].isdigit()]:
        links = n.links.index[n.links[column].eq(CO2_ATMOSPHERE)]
        if links.empty:
            continue
        flows = getattr(n.links_t, f"p{column[3:]}", pd.DataFrame(index=n.snapshots))
        flows = -flows.reindex(index=n.snapshots, columns=links).fillna(0.0)
        rows.append(pd.DataFrame({"tco2": flows.mul(w, axis=0).sum(), "carrier": n.links.loc[links, "carrier"]}))
    frame = pd.concat(rows)
    countries = set(n.buses.country.dropna()) - {""}
    prefix = pd.Series(frame.index.str[:2], index=frame.index)
    frame["country"] = prefix.where(prefix.isin(countries), "EU-level")
    net = float(-n.stores_t.p[CO2_ATMOSPHERE].reindex(n.snapshots).fillna(0.0) @ w)
    if not np.isclose(frame.tco2.sum(), net, rtol=1e-6):
        raise ValueError("Link flows do not close the CO2 atmosphere balance.")
    return frame, net


def cost_metrics(n):
    """Europe-wide resource cost, cost incl. CO2 at the one 2035 price, emissions, German domestic costs."""
    policy = co2_policy(n)
    emissions, net_emissions = co2_emissions(n)
    rows = []
    for kind, data in [("CAPEX", n.statistics.capex(groupby=False)), ("OPEX", n.statistics.opex(groupby=False))]:
        for (component, name), value in data.items():
            if not np.isfinite(value):
                continue
            frame = component_frame(n, component)
            carrier = frame.at[name, "carrier"] if "carrier" in frame and name in frame.index else component
            carrier = component if pd.isna(carrier) or str(carrier) == "" else carrier
            if kind == "OPEX" and component == "Store" and name == CO2_ATMOSPHERE:
                category = "CO2 payments"
            else:
                category = map_cost_category(component, carrier, kind.lower())
            rows.append({"geography": "Europe", "kind": kind, "cost_category": category,
                         "cost_bn_eur": float(value) / 1e9})
            if german_domestic_asset(n, component, name):
                rows.append({"geography": "Germany domestic", "kind": kind, "cost_category": category,
                             "cost_bn_eur": float(value) / 1e9})
    audit = pd.DataFrame(rows)
    resource = audit[~audit.cost_category.isin(["CO2 payments", "Unserved heat penalty"])]
    grouped = resource.groupby(["geography", "kind", "cost_category"], as_index=False).cost_bn_eur.sum()
    totals = grouped.groupby("geography").cost_bn_eur.sum()
    by_kind = grouped[grouped.geography.eq("Germany domestic")].groupby("kind").cost_bn_eur.sum()
    german = emissions.country.eq("DE")
    german_emissions = float(emissions.loc[german, "tco2"].sum())
    german_power = float(emissions.loc[german & emissions.carrier.isin(THERMAL_CARRIERS), "tco2"].sum())
    resource_cost = float(totals.get("Europe", 0.0))
    metrics = {
        "european_resource_cost_bn_eur": resource_cost,
        "european_cost_incl_co2_bn_eur": resource_cost + CO2_PRICE * net_emissions / 1e9,
        "co2_payments_in_opex_bn_eur": float(audit.loc[audit.cost_category.eq("CO2 payments")
                                                       & audit.geography.eq("Europe"), "cost_bn_eur"].sum()),
        "unserved_heat_penalty_bn_eur": float(audit.loc[audit.cost_category.eq("Unserved heat penalty")
                                                        & audit.geography.eq("Europe"), "cost_bn_eur"].sum()),
        "net_co2_emissions_mt": net_emissions / 1e6,
        "german_co2_emissions_mt": german_emissions / 1e6,
        "german_power_chp_co2_emissions_mt": german_power / 1e6,
        "german_fixed_cost_bn_eur": float(by_kind.get("CAPEX", 0.0)),
        "german_variable_opex_bn_eur": float(by_kind.get("OPEX", 0.0)),
        "german_co2_payments_bn_eur": CO2_PRICE * german_emissions / 1e9,
        "model_objective_bn_eur": float(n.objective) / 1e9,
        **policy,
    }
    return metrics, grouped


def storage_revenue_metrics(n, reference_price, technology, year=YEAR):
    """Energy-arbitrage revenue at the hourly load-weighted German reference price.

    Revenue = sum_t price_t x (grid discharge_t - grid charging_t) x w_t, per kW of AC
    output. Fleet cost = annuity + FOM (capital_cost) of chargers, dischargers and stores
    of every vintage in the 2035 fleet. New-build cost = one new unit per kW AC at the
    2035 cost data: charger 1 kW, discharger 1/eta kW, Store D/eta kWh.
    """
    stores, chargers, dischargers = storage_indices(n, technology, "DE")
    w = weights(n)
    price = reference_price.reindex(n.snapshots).fillna(0.0)
    charge_mw = link_flow_series(n, chargers, "input")
    discharge_mw = link_flow_series(n, dischargers, "output")
    charge_mwh = float((charge_mw * w).sum())
    discharge_mwh = float((discharge_mw * w).sum())
    charging_cost = float((charge_mw * price * w).sum())
    discharge_revenue = float((discharge_mw * price * w).sum())
    net_revenue = discharge_revenue - charging_cost
    link_power_mw = float(nominal(n.links.loc[dischargers], "p_nom").sum())
    power_mw = float((nominal(n.links.loc[dischargers], "p_nom") * n.links.loc[dischargers, "efficiency"]).sum())
    store_energy_mwh = float(nominal(n.stores.loc[stores], "e_nom").sum())
    energy_mwh = store_energy_mwh * power_mw / link_power_mw if link_power_mw else 0.0
    fleet_cost = float(
        (n.links.loc[chargers, "capital_cost"] * nominal(n.links.loc[chargers], "p_nom")).sum()
        + (n.links.loc[dischargers, "capital_cost"] * nominal(n.links.loc[dischargers], "p_nom")).sum()
        + (n.stores.loc[stores, "capital_cost"] * nominal(n.stores.loc[stores], "e_nom")).sum())
    duration = REVENUE_DURATION_H.get(technology)
    new_chargers = chargers[n.links.loc[chargers, "build_year"].eq(year).to_numpy()]
    new_dischargers = dischargers[n.links.loc[dischargers, "build_year"].eq(year).to_numpy()]
    new_stores = stores[n.stores.loc[stores, "build_year"].eq(year).to_numpy()]
    if duration and len(new_chargers) and len(new_dischargers) and len(new_stores):
        eta = n.links.loc[new_dischargers, "efficiency"].mean()
        new_build_cost = (n.links.loc[new_chargers, "capital_cost"].mean()
                          + (n.links.loc[new_dischargers, "capital_cost"].mean()
                             + duration * n.stores.loc[new_stores, "capital_cost"].mean()) / eta) / 1e3
    else:
        new_build_cost = np.nan
    built = power_mw > 1e-3
    return {
        "technology": technology, "power_gw": power_mw / 1e3, "energy_gwh": energy_mwh / 1e3,
        "charge_twh": charge_mwh / 1e6, "discharge_twh": discharge_mwh / 1e6,
        "charging_cost_m_eur": charging_cost / 1e6, "discharge_revenue_m_eur": discharge_revenue / 1e6,
        "net_revenue_m_eur": net_revenue / 1e6,
        "revenue_eur_per_kw_a": net_revenue / (power_mw * 1e3) if built else np.nan,
        "charge_price_eur_mwh": charging_cost / charge_mwh if charge_mwh else np.nan,
        "discharge_price_eur_mwh": discharge_revenue / discharge_mwh if discharge_mwh else np.nan,
        "fleet_cost_m_eur": fleet_cost / 1e6,
        "fleet_cost_eur_per_kw_a": fleet_cost / (power_mw * 1e3) if built else np.nan,
        "cost_coverage_pct": 100 * net_revenue / fleet_cost if fleet_cost else np.nan,
        "new_build_cost_eur_per_kw_a": new_build_cost,
    }


# --- transmission -------------------------------------------------------------
NORTH_LATITUDE = 52.0          # DE2 2, DE2 3 and DE2 5 lie north of it
BINDING_EUR_PER_MWH = 0.1      # line/link dual per MWh above which a limit counts as binding
MIN_CONGESTION_MW = 100.0      # corridors below this count as not built
MIN_ASSET_MW = 1.0


def grid_metrics(n):
    """German transmission capacity, expansion, north-to-south transfer and congestion.

    DC links carry a mirrored '-reversed' link of equal capacity; only the forward link
    is counted, so DC capacity is not doubled.
    """
    w = weights(n)
    lines = n.lines

    def dual(frame, columns):
        return frame.reindex(index=n.snapshots, columns=columns).fillna(0.0).abs()

    ac_flow = (n.lines_t.p0[lines.index] - n.lines_t.p1[lines.index]) / 2
    ac_shadow = pd.DataFrame(np.maximum(dual(n.lines_t.mu_upper, lines.index).to_numpy(),
                                        dual(n.lines_t.mu_lower, lines.index).to_numpy()),
                             index=n.snapshots, columns=lines.index).div(w, axis=0)
    ac = pd.DataFrame({
        "kind": "AC", "bus0": lines.bus0, "bus1": lines.bus1, "length_km": lines.length,
        "start_gw": lines.s_nom_min.where(lines.s_nom_extendable, lines.s_nom) / 1e3,
        "capacity_gw": nominal(lines, "s_nom") / 1e3,
        "usable_gw": nominal(lines, "s_nom") * lines.s_max_pu / 1e3,
        "capital_cost": lines.capital_cost,
    })
    ac.index = "AC " + lines.index.astype(str)
    dc_all = n.links[n.links.carrier.eq("DC")]
    forward = dc_all[~dc_all.index.str.endswith("-reversed")]
    reverse = forward.index + "-reversed"
    has_reverse = reverse.isin(dc_all.index)
    dc_flow = n.links_t.p0.reindex(index=n.snapshots, columns=forward.index).fillna(0.0)
    dc_shadow = dual(n.links_t.mu_upper, forward.index)
    mirrored_duals = dual(n.links_t.mu_upper, reverse)
    for asset, mirrored, exists in zip(forward.index, reverse, has_reverse):
        if exists:
            dc_flow[asset] = dc_flow[asset] - n.links_t.p0[mirrored]
            dc_shadow[asset] = np.maximum(dc_shadow[asset], mirrored_duals[mirrored])
    dc_shadow = dc_shadow.div(w, axis=0)
    # Line and link names can coincide, so both get a kind prefix.
    ac_flow.columns = ac_shadow.columns = "AC " + lines.index.astype(str)
    dc_flow.columns = dc_shadow.columns = "DC " + forward.index.astype(str)
    dc = pd.DataFrame({
        "kind": "DC", "bus0": forward.bus0, "bus1": forward.bus1, "length_km": forward.length,
        "start_gw": forward.p_nom_min.where(forward.p_nom_extendable, forward.p_nom) / 1e3,
        "capacity_gw": nominal(forward, "p_nom") / 1e3,
        "usable_gw": nominal(forward, "p_nom") * forward.p_max_pu / 1e3,
        "capital_cost": forward.capital_cost,
    })
    dc.index = "DC " + forward.index.astype(str)
    assets = pd.concat([ac, dc])
    flows = pd.concat([ac_flow, dc_flow], axis=1)
    shadow = pd.concat([ac_shadow, dc_shadow], axis=1)
    country0 = bus_country(n, assets.bus0).to_numpy()
    country1 = bus_country(n, assets.bus1).to_numpy()
    assets["scope"] = np.select([(country0 == "DE") & (country1 == "DE"), (country0 == "DE") | (country1 == "DE")],
                                ["DE internal", "DE cross-border"], "non-DE")
    assets["neighbour"] = np.where(assets.scope.eq("DE cross-border"),
                                   np.where(country0 == "DE", country1, country0), "")
    first = (assets.bus0 <= assets.bus1).to_numpy()
    assets["node_a"] = np.where(first, assets.bus0, assets.bus1)
    assets["node_b"] = np.where(first, assets.bus1, assets.bus0)
    orientation = pd.Series(np.where(first, 1.0, -1.0), index=assets.index)
    assets["corridor"] = assets.node_a + " - " + assets.node_b + " " + assets.kind
    binding = (shadow > BINDING_EUR_PER_MWH) & (assets.capacity_gw * 1e3 >= MIN_ASSET_MW)
    oriented = flows.mul(orientation, axis=1)

    rows, corridor_flow, corridor_binding = [], {}, {}
    for corridor, members in assets[assets.scope.ne("non-DE")].groupby("corridor", sort=False):
        idx = members.index
        flow = oriented[idx].sum(axis=1)
        usable_mw = members.usable_gw.sum() * 1e3
        built = usable_mw >= MIN_CONGESTION_MW
        bound = binding[idx].any(axis=1) if built else pd.Series(False, index=n.snapshots)
        expansion = members.capacity_gw - members.start_gw
        rows.append({
            "corridor": corridor, "kind": members.kind.iloc[0], "node_a": members.node_a.iloc[0],
            "node_b": members.node_b.iloc[0], "scope": members.scope.iloc[0],
            "neighbour": members.neighbour.iloc[0], "length_km": float(members.length_km.max()),
            "start_gw": float(members.start_gw.sum()), "capacity_gw": float(members.capacity_gw.sum()),
            "usable_gw": float(members.usable_gw.sum()), "expansion_gw": float(expansion.sum()),
            "expansion_gw_km": float((expansion * members.length_km).sum()),
            "expansion_capex_m_eur": float((expansion * 1e3 * members.capital_cost).sum()) / 1e6,
            "net_a_to_b_twh": float((flow * w).sum()) / 1e6,
            "binding_hours": float((bound.astype(float) * w).sum()),
            "built_for_congestion": bool(built),
        })
        corridor_flow[corridor] = flow
        corridor_binding[corridor] = bound
    corridors = pd.DataFrame(rows).set_index("corridor")
    corridor_flow = pd.DataFrame(corridor_flow)

    latitude = n.buses.y
    internal = corridors[corridors.scope.eq("DE internal")]
    north_a = internal.node_a.map(latitude).ge(NORTH_LATITUDE)
    north_b = internal.node_b.map(latitude).ge(NORTH_LATITUDE)
    crossing = internal.index[(north_a != north_b).to_numpy()]
    sign = pd.Series(np.where(north_a[crossing], 1.0, -1.0), index=crossing)
    transfer = corridor_flow[crossing].mul(sign, axis=1).sum(axis=1)

    def capacity_weighted_binding_hours(selection):
        rows_ = corridors.loc[selection]
        rows_ = rows_[rows_.built_for_congestion]
        if rows_.empty:
            return 0.0
        share = (pd.DataFrame(corridor_binding)[rows_.index].astype(float).mul(rows_.usable_gw, axis=1).sum(axis=1)
                 / rows_.usable_gw.sum())
        return float((share * w).sum())

    border = corridors[corridors.scope.eq("DE cross-border")]
    metrics = {
        "internal_ac_gw": float(internal.loc[internal.kind.eq("AC"), "capacity_gw"].sum()),
        "internal_dc_gw": float(internal.loc[internal.kind.eq("DC"), "capacity_gw"].sum()),
        "internal_ac_start_gw": float(internal.loc[internal.kind.eq("AC"), "start_gw"].sum()),
        "internal_dc_start_gw": float(internal.loc[internal.kind.eq("DC"), "start_gw"].sum()),
        "internal_expansion_ac_gw": float(internal.loc[internal.kind.eq("AC"), "expansion_gw"].sum()),
        "internal_expansion_dc_gw": float(internal.loc[internal.kind.eq("DC"), "expansion_gw"].sum()),
        "internal_expansion_gw_km": float(internal.expansion_gw_km.sum()),
        "internal_expansion_capex_m_eur": float(internal.expansion_capex_m_eur.sum()),
        "cross_border_gw": float(border.capacity_gw.sum()),
        "north_south_net_twh": float((transfer * w).sum()) / 1e6,
        "north_south_peak_gw": float(transfer.max()) / 1e3,
        "north_south_usable_gw": float(internal.loc[crossing, "usable_gw"].sum()),
        "internal_binding_hours_capacity_weighted": capacity_weighted_binding_hours(internal.index),
    }
    return metrics, corridors.reset_index(), transfer / 1e3


def europe_corridors(n):
    """Optimised capacity of every transmission corridor in the model (all countries), one row per
    unordered node pair and kind. Parallel circuits are summed; each DC link is counted once (the
    mirrored '-reversed' link is skipped)."""
    ac_buses = n.buses.index[n.buses.carrier.eq("AC")]
    lines = n.lines[n.lines.bus0.isin(ac_buses) & n.lines.bus1.isin(ac_buses)]
    dc = n.links[n.links.carrier.eq("DC") & ~n.links.index.str.endswith("-reversed")]
    dc = dc[dc.bus0.isin(ac_buses) & dc.bus1.isin(ac_buses)]
    frame = pd.concat([
        pd.DataFrame({"kind": "AC", "bus0": lines.bus0, "bus1": lines.bus1,
                      "start_gw": lines.s_nom_min.where(lines.s_nom_extendable, lines.s_nom) / 1e3,
                      "capacity_gw": nominal(lines, "s_nom") / 1e3}),
        pd.DataFrame({"kind": "DC", "bus0": dc.bus0, "bus1": dc.bus1,
                      "start_gw": dc.p_nom_min.where(dc.p_nom_extendable, dc.p_nom) / 1e3,
                      "capacity_gw": nominal(dc, "p_nom") / 1e3}),
    ])
    first = (frame.bus0 <= frame.bus1).to_numpy()
    frame["node_a"] = np.where(first, frame.bus0, frame.bus1)
    frame["node_b"] = np.where(first, frame.bus1, frame.bus0)
    out = frame.groupby(["node_a", "node_b", "kind"], as_index=False)[["start_gw", "capacity_gw"]].sum()
    country_a = bus_country(n, out.node_a).to_numpy()
    country_b = bus_country(n, out.node_b).to_numpy()
    out["scope"] = np.select([(country_a == "DE") & (country_b == "DE"), (country_a == "DE") | (country_b == "DE")],
                             ["DE internal", "DE cross-border"], "non-DE")
    return out


# --- spatial tables -------------------------------------------------------------
def storage_by_node(n):
    """Rated AC output [GW] and AC-deliverable energy [GWh] per German node and technology."""
    rows = []
    for technology in STORAGE_TECHS:
        stores, _, dischargers = storage_indices(n, technology, "DE")
        if not len(dischargers):
            continue
        discharge = n.links.loc[dischargers]
        power = nominal(discharge, "p_nom") * discharge.efficiency / 1e3
        store_rows = n.stores.loc[stores]
        efficiency = store_rows.bus.map(discharge.groupby("bus0").efficiency.mean())
        energy = nominal(store_rows, "e_nom") / 1e3 * efficiency.fillna(float(discharge.efficiency.mean()))
        if any(node is None for node in list(power.index.map(node_of)) + list(energy.index.map(node_of))):
            raise ValueError(f"{technology}: a German asset has no node code in its name.")
        frame = pd.concat([power.groupby(power.index.map(node_of)).sum().rename("power_gw"),
                           energy.groupby(energy.index.map(node_of)).sum().rename("energy_gwh")], axis=1)
        for node, row in frame.fillna(0.0).iterrows():
            rows.append({"technology": technology, "node": node, "power_gw": float(row.power_gw),
                         "energy_gwh": float(row.energy_gwh)})
    units = n.storage_units[n.storage_units.carrier.eq("PHS") & n.storage_units.index.str.startswith("DE")]
    power = nominal(units, "p_nom") / 1e3
    energy = power * units.max_hours * units.efficiency_dispatch
    if any(node is None for node in units.index.map(node_of)):
        raise ValueError("A German PHS unit has no node code in its name.")
    for node in sorted(set(units.index.map(node_of))):
        mask = units.index.map(node_of) == node
        rows.append({"technology": "PHS", "node": node, "power_gw": float(power[mask].sum()),
                     "energy_gwh": float(energy[mask].sum())})
    return rows


def de_electric_buses(n):
    return n.buses.index[n.buses.index.str.startswith("DE") & n.buses.carrier.isin(ELECTRIC_BUS_CARRIERS)]


def link_electric_capacity(n, index, buses):
    """Electrical output capacity [MW] of links through the efficiency of their electric port."""
    if not len(index):
        return pd.Series(dtype=float)
    links = n.links.loc[index]
    total = pd.Series(0.0, index=index)
    for port in range(1, 5):
        bus_column = f"bus{port}"
        if bus_column not in links.columns:
            continue
        on_electric = links[bus_column].isin(buses)
        if not on_electric.any():
            continue
        efficiency_column = "efficiency" if port == 1 else f"efficiency{port}"
        efficiency = pd.to_numeric(links.get(efficiency_column, pd.Series(0.0, index=index)),
                                   errors="coerce").fillna(0.0)
        total += (nominal(links, "p_nom") * efficiency).where(on_electric, 0.0)
    return total


GENERATION_MAP_GROUPS = {
    "Onshore wind": ("generator", ["onwind"]),
    "Offshore wind": ("generator", ["offwind-ac", "offwind-dc", "offwind-float"]),
    "Solar PV": ("generator", ["solar", "solar-hsat", "solar rooftop"]),
    "Gas-fired": ("link", ["OCGT", "CCGT", "urban central gas CHP", "urban central gas CHP CC"]),
    "Coal and lignite": ("link", ["coal", "lignite", "urban central coal CHP", "urban central lignite CHP"]),
    "Biomass and waste": ("link", ["urban central solid biomass CHP", "urban central solid biomass CHP CC",
                                   "waste CHP", "waste CHP CC", "solid biomass", "biogas"]),
    "Hydrogen, oil and hydro": ("mixed", None),
}


def generation_by_node(n):
    """German electrical output capacity per node [GW] by technology group (storage excluded)."""
    buses = de_electric_buses(n)
    generators = n.generators[n.generators.bus.isin(buses)]
    links = n.links[n.links.index.str.startswith("DE")]
    units = n.storage_units[n.storage_units.bus.isin(buses)]

    def plain(bus):
        return str(bus).replace(" low voltage", "")

    def generator_gw(carriers):
        selected = generators[generators.carrier.isin(carriers)]
        return (nominal(selected, "p_nom") / 1e3).groupby(selected.bus.map(plain).to_numpy()).sum()

    def link_gw(carriers):
        selected = links[links.carrier.isin(carriers)]
        total = pd.Series(dtype=float)
        for port in range(1, 5):
            column = f"bus{port}"
            if column not in selected.columns:
                continue
            on_electric = selected[selected[column].isin(buses)]
            if not len(on_electric):
                continue
            efficiency_column = "efficiency" if port == 1 else f"efficiency{port}"
            efficiency = pd.to_numeric(on_electric[efficiency_column], errors="coerce").fillna(0.0)
            capacity = nominal(on_electric, "p_nom") * efficiency / 1e3
            total = total.add(capacity.groupby(on_electric[column].map(plain).to_numpy()).sum(), fill_value=0.0)
        return total

    def storage_unit_gw(carriers):
        # StorageUnit p_nom is the power at the bus.
        selected = units[units.carrier.isin(carriers)]
        return (nominal(selected, "p_nom") / 1e3).groupby(selected.bus.map(plain).to_numpy()).sum()

    h2_oil = ["H2 CCGT", "H2 OCGT", "H2 Fuel Cell", "urban central H2 CHP", "H2 retrofit OCGT",
              "H2 retrofit CCGT", "oil", "urban central oil CHP"]
    rows = []
    for group, (kind, carriers) in GENERATION_MAP_GROUPS.items():
        if kind == "generator":
            values = generator_gw(carriers)
        elif kind == "link":
            values = link_gw(carriers)
        else:
            values = link_gw(h2_oil).add(generator_gw(["ror"]), fill_value=0.0).add(
                storage_unit_gw(["hydro"]), fill_value=0.0)
        for node, value in values.items():
            rows.append({"group": group, "node": node, "capacity_gw": float(value)})
    return rows


def nonde_nominal_manifest(n):
    """Nominal capacity of every non-German physical asset (commodity accounting excluded).

    A branch asset counts as non-German when bus0 is a non-German bus and every other
    connected bus is non-German too (unused bus columns are empty). Cross-border lines
    and links are compared separately through the corridor table.
    """
    commodity = {"gas primary", "oil primary", "gas", "oil", "coal", "lignite", "uranium", "methanol",
                 "co2", "co2 stored", "co2 sequestered", "non-sequestered HVC"}
    specs = {"Generator": ("p_nom", "bus"), "Link": ("p_nom", None), "Store": ("e_nom", "bus"),
             "StorageUnit": ("p_nom", "bus"), "Line": ("s_nom", None), "Transformer": ("s_nom", None)}
    records = []
    for component, (attr, bus_column) in specs.items():
        frame = component_frame(n, component)
        if frame.empty:
            continue
        if bus_column:
            mask = scope_mask(n, frame[bus_column], "non-DE")
        else:
            columns = [c for c in frame.columns if c.startswith("bus") and c[3:].isdigit()]
            masks = []
            for column in columns:
                bus = frame[column].fillna("").astype(str)
                valid = bus.isin(n.buses.index).to_numpy()
                foreign = valid & bus_country(n, bus).ne("DE").to_numpy()
                masks.append(foreign if column == "bus0" else (bus.eq("").to_numpy() | foreign))
            mask = np.logical_and.reduce(masks) if masks else np.zeros(len(frame), dtype=bool)
        selected = frame.index[mask]
        if "carrier" in frame:
            selected = selected[~frame.loc[selected, "carrier"].astype(str).isin(commodity)]
        for asset, value in nominal(frame.loc[selected], attr).items():
            records.append({"component": component, "asset": asset, "capacity": float(value)})
    return pd.DataFrame(records).set_index(["component", "asset"]).capacity


# --- German electricity balance per snapshot ------------------------------------
def balance_group(carrier):
    carrier = str(carrier)
    groups = [
        ({"solar", "solar-hsat", "solar rooftop"}, "Solar PV"), ({"onwind"}, "Onshore wind"),
        ({"offwind-ac", "offwind-dc", "offwind-float"}, "Offshore wind"), ({"ror", "hydro"}, "Hydro"),
        ({"PHS"}, "PHS"), ({"battery discharger"}, "Utility Li-ion discharge"),
        ({"battery charger"}, "Utility Li-ion charging"), ({"home battery discharger"}, "Home battery discharge"),
        ({"home battery charger"}, "Home battery charging"), ({"iron-air discharger"}, "Iron-air discharge"),
        ({"iron-air charger"}, "Iron-air charging"), ({"aCAES RESC continuous discharge"}, "A-CAES discharge"),
        ({"aCAES RESC continuous charge"}, "A-CAES charging"), ({"OCGT"}, "Gas OCGT"), ({"CCGT"}, "Gas CCGT"),
        (set(THERMAL_GROUPS["Gas CHP"]), "Gas CHP"), (set(THERMAL_GROUPS["Hydrogen power"]), "Hydrogen power"),
        (set(THERMAL_GROUPS["Coal and lignite"]), "Coal and lignite"),
        (set(THERMAL_GROUPS["Biomass and biogas"]), "Biomass and biogas"),
        (set(THERMAL_GROUPS["Oil"] + THERMAL_GROUPS["Waste"]), "Oil and waste"),
        ({"AC", "DC"}, "Cross-border electricity"),
        ({"electricity distribution grid"}, "Distribution-grid losses"),
        ({"electricity", "industry electricity", "agriculture electricity", "agriculture machinery electric"},
         "Electricity demand"),
        ({"BEV charger"}, "BEV charging"),
        ({"H2 Electrolysis", "methanolisation", "Fischer-Tropsch", "Sabatier"}, "Electrolysis and PtX"),
    ]
    for carriers, group in groups:
        if carrier in carriers:
            return group
    if "heat pump" in carrier.lower():
        return "Heat pumps"
    if "resistive heater" in carrier.lower():
        return "Resistive heating"
    if "unserved" in carrier.lower() or "demand shedding" in carrier.lower():
        return "Unserved demand"
    return "Other"


def electricity_balance(n, net_imports_mw=None):
    """Signed German AC + low-voltage balance per snapshot and group [GW] (supply +, withdrawal -).

    The AC/DC branch terms at German buses mix cross-border flows with the losses of
    internal lines. When the German-terminal net imports are given, they are split off and
    the remainder is booked as transmission losses.
    """
    common = dict(bus_carrier=sorted(ELECTRIC_BUS_CARRIERS), nice_names=False, groupby=["bus", "carrier"])
    try:
        raw = n.statistics.energy_balance(groupby_time=False, **common)
    except TypeError:
        raw = n.statistics.energy_balance(aggregate_time=False, **common)
    buses = raw.index.get_level_values("bus")
    de_rows = np.array([(bus in n.buses.index and str(n.buses.at[bus, "country"]) == "DE")
                        or str(bus).startswith("DE") for bus in buses])
    by_carrier = raw.loc[de_rows].groupby(level="carrier").sum().T.fillna(0.0) / 1e3
    by_carrier.columns = [balance_group(carrier) for carrier in by_carrier.columns]
    grouped = by_carrier.T.groupby(level=0).sum().T
    out = grouped.drop(columns=["Cross-border electricity", "PHS", "Other"], errors="ignore")
    cross = grouped.get("Cross-border electricity", pd.Series(0.0, index=grouped.index))
    phs = grouped.get("PHS", pd.Series(0.0, index=grouped.index))
    other = grouped.get("Other", pd.Series(0.0, index=grouped.index))
    if net_imports_mw is not None:
        net_imports = net_imports_mw.reindex(grouped.index).fillna(0.0) / 1e3
        out["Transmission losses"] = cross - net_imports
        cross = net_imports
    out["Electricity imports"] = cross.clip(lower=0.0)
    out["Electricity exports"] = cross.clip(upper=0.0)
    out["PHS discharge"] = phs.clip(lower=0.0)
    out["PHS charging"] = phs.clip(upper=0.0)
    out["Other supply"] = other.clip(lower=0.0)
    out["Other demand"] = other.clip(upper=0.0)
    out.index = snapshot_times(n)
    return out


# --- flexibility decomposition (daily / weekly / annual) -------------------------
FLEX_SUPPLY = ["onwind", "offwind-ac", "offwind-dc", "solar", "solar-hsat", "solar rooftop", "ror"]
FLEX_DEMAND = ["electricity", "agriculture electricity", "industry electricity", "agriculture machinery electric",
               "land transport EV", "rural air heat pump", "rural ground heat pump",
               "urban decentral air heat pump", "rural resistive heater", "urban decentral resistive heater"]
FLEX_BUS_CARRIERS = ["low voltage", "AC", "EV battery"]
SCALES = ["Daily", "Weekly", "Annual"]


def _expand_to_hourly(frame):
    work = frame.T.copy()
    work.index = pd.to_datetime(work.index)
    resolution_h = (work.index[1] - work.index[0]).total_seconds() / 3600
    hourly_index = pd.date_range(work.index[0], work.index[-1] + pd.Timedelta(hours=resolution_h - 1), freq="1h")
    hourly = work.reindex(hourly_index).ffill().T
    if not np.isclose(frame.to_numpy().sum() * resolution_h, hourly.to_numpy().sum(), rtol=1e-9, atol=1e-6):
        raise ValueError("Hourly expansion does not conserve energy")
    return hourly


def _flexibility_curve(series, scale):
    if scale == "Daily":
        return series - series.resample("D").transform("mean")
    if scale == "Weekly":
        return series.resample("D").transform("mean") - series.resample("W").transform("mean")
    return series.resample("W").transform("mean") - series.mean()


def flexibility_decomposition(n):
    """Residual-load variability per timescale and each carrier's aligned contribution [TWh/a]."""
    buses = n.buses[n.buses.index.str.startswith("DE") & n.buses.carrier.isin(FLEX_BUS_CARRIERS)].index
    common = dict(bus_carrier=FLEX_BUS_CARRIERS, groupby=["bus", "carrier"], nice_names=False)
    try:
        supply = n.statistics.supply(groupby_time=False, **common)
        demand = n.statistics.withdrawal(groupby_time=False, **common)
    except TypeError:
        supply = n.statistics.supply(aggregate_time=False, **common)
        demand = n.statistics.withdrawal(aggregate_time=False, **common)
    supply = supply[supply.index.get_level_values("bus").isin(buses)].groupby("carrier").sum()
    demand = demand[demand.index.get_level_values("bus").isin(buses)].groupby("carrier").sum()
    if "land transport EV" in demand.index and "BEV charger" in demand.index:
        bev_efficiency = demand.loc["land transport EV"].sum() / demand.loc["BEV charger"].sum()
        supply = supply.drop("BEV charger", errors="ignore")
        demand = demand.drop("BEV charger", errors="ignore")
        demand.loc["land transport EV"] = demand.loc["land transport EV"] / bev_efficiency
    if "electricity distribution grid" in supply.index and "electricity distribution grid" in demand.index:
        demand.loc["electricity distribution grid losses"] = (supply.loc["electricity distribution grid"]
                                                              - demand.loc["electricity distribution grid"]).abs()
        supply = supply.drop("electricity distribution grid", errors="ignore")
        demand = demand.drop("electricity distribution grid", errors="ignore")
    difference = supply.sum() - demand.sum()
    supply.loc["balance adjustment / import"] = difference.clip(upper=0).abs()
    demand.loc["balance adjustment / export"] = difference.clip(lower=0)
    supply = supply[supply.any(axis=1)]
    demand = demand[demand.any(axis=1)]
    if float((supply.sum() - demand.sum()).abs().max()) > 1e-3:
        raise ValueError("German electricity balance does not close.")
    supply_h, demand_h = _expand_to_hourly(supply), _expand_to_hourly(demand)
    residual = (demand_h.loc[demand_h.index.intersection(FLEX_DEMAND)].sum()
                - supply_h.loc[supply_h.index.intersection(FLEX_SUPPLY)].sum())
    needs, contributions = [], []
    for scale in SCALES:
        curve = _flexibility_curve(residual, scale)
        sign = np.sign(curve)
        needs.append({"scale": scale, "need_twh": 0.5 * curve.abs().sum() / 1e6})
        for frame, direction, multiplier, inflexible in [(supply_h, "Supply", 1.0, FLEX_SUPPLY),
                                                         (demand_h, "Demand", -1.0, FLEX_DEMAND)]:
            for carrier in frame.index:
                technology_curve = _flexibility_curve(multiplier * frame.loc[carrier], scale)
                contributions.append({"scale": scale, "direction": direction, "carrier": carrier,
                                      "contribution_twh": 0.5 * (technology_curve * sign).sum() / 1e6,
                                      "is_inflexible": carrier in inflexible})
    return needs, contributions


# --- reference system by horizon ------------------------------------------------
ROLE_PANELS = {
    "Wind and solar": {
        "Onshore wind": ("generator", ["onwind"]),
        "Offshore wind": ("generator", ["offwind-ac", "offwind-dc", "offwind-float"]),
        "Solar PV": ("generator", ["solar", "solar-hsat", "solar rooftop"]),
    },
    "Firm capacity": {
        "Gas CHP": ("link", ["urban central gas CHP", "urban central gas CHP CC"]),
        "Gas OCGT": ("link", ["OCGT"]),
        "Gas CCGT": ("link", ["CCGT"]),
        "Coal and lignite": ("link", ["coal", "lignite", "urban central coal CHP", "urban central lignite CHP"]),
        "Biomass and waste": ("link", ["urban central solid biomass CHP", "urban central solid biomass CHP CC",
                                       "waste CHP", "waste CHP CC", "solid biomass", "biogas"]),
        "Hydrogen, oil and hydro": ("mixed", None),
    },
    "Storage discharge": {
        "Utility Li-ion": ("link", ["battery discharger"]),
        "Home battery": ("link", ["home battery discharger"]),
        "PHS": ("storage_unit", ["PHS"]),
    },
}
DEMAND_FLEXIBILITY = {
    "BEV smart charging": ["BEV charger"],
    "Decentral power-to-heat": ["urban decentral air heat pump", "rural ground heat pump", "rural air heat pump",
                                "urban decentral resistive heater", "rural resistive heater"],
    "Central power-to-heat": ["urban central air heat pump", "urban central resistive heater"],
    "Electrolysis": ["H2 Electrolysis"],
}


def reference_roles(n, year):
    """German capacity by system role (reference overview definition) for one horizon."""
    buses = de_electric_buses(n)
    german_links = n.links[n.links.index.str.startswith("DE")]
    h2_oil = ["H2 CCGT", "H2 OCGT", "H2 Fuel Cell", "urban central H2 CHP", "H2 retrofit OCGT",
              "H2 retrofit CCGT", "oil", "urban central oil CHP"]

    def generator_gw(carriers):
        selected = n.generators[n.generators.bus.isin(buses) & n.generators.carrier.isin(carriers)]
        return float(nominal(selected, "p_nom").sum()) / 1e3

    def storage_unit_gw(carriers):
        # StorageUnit p_nom is the power at the bus.
        selected = n.storage_units[n.storage_units.bus.isin(buses) & n.storage_units.carrier.isin(carriers)]
        return float(nominal(selected, "p_nom").sum()) / 1e3

    def link_gw(carriers):
        selected = german_links[german_links.carrier.isin(carriers)]
        return float(link_electric_capacity(n, selected.index, buses).sum()) / 1e3

    def withdrawal(carriers):
        selected = german_links[german_links.carrier.isin(carriers)]
        total = pd.Series(0.0, index=n.snapshots)
        for port in range(5):
            column = f"bus{port}"
            if column not in selected.columns:
                continue
            on_bus = selected[selected[column].isin(buses)]
            if not len(on_bus):
                continue
            total += getattr(n.links_t, f"p{port}").reindex(index=n.snapshots, columns=on_bus.index).fillna(0.0).sum(axis=1)
        return total

    rows = []
    for panel, entries in ROLE_PANELS.items():
        for technology, (kind, carriers) in entries.items():
            if kind == "generator":
                value = generator_gw(carriers)
            elif kind == "link":
                value = link_gw(carriers)
            elif kind == "storage_unit":
                value = storage_unit_gw(carriers)
            else:
                value = link_gw(h2_oil) + generator_gw(["ror"]) + storage_unit_gw(["hydro"])
            rows.append({"year": year, "panel": panel, "technology": technology, "gw": value})
    ev_store = n.stores[n.stores.carrier.eq("EV battery") & n.stores.index.str.startswith("DE")]
    bev_flexible = float(nominal(ev_store, "e_nom").sum()) > 0.0
    series = {label: withdrawal(carriers) for label, carriers in DEMAND_FLEXIBILITY.items()
              if bev_flexible or label != "BEV smart charging"}
    for label, values in series.items():
        rows.append({"year": year, "panel": "Flexible demand (peak withdrawal)", "technology": label,
                     "gw": float(values.max()) / 1e3})
    coincident = float(sum(series.values()).max()) / 1e3
    return rows, coincident


def annual_generation_mix(n, year):
    """German annual electricity supply and withdrawal by group [TWh] from the signed balance."""
    balance = electricity_balance(n, trade_series(n)[0].net_imports_mw)
    hours = float(weights(n).iloc[0])
    annual = balance.sum() * hours / 1e3
    return [{"year": year, "group": group, "twh": float(value)} for group, value in annual.items()]


# =============================================================================
# Extraction of one case
# =============================================================================
def run_info(n, case, spec):
    meta = n.meta
    solving = meta.get("solving", {})
    solver = solving.get("solver", {})
    options = solving.get("solver_options", {}).get(solver.get("options", ""), {})
    fixed = meta.get("fixed_co2_price", {}) or {}
    sector = meta.get("sector", {})
    path = Path(spec["path"])
    return {
        "case": case, "label": LABELS[case], "run": spec["run"], "branch": spec["branch"],
        "formulation": spec["formulation"], "network": path.relative_to(REPO).as_posix(),
        "file_size_gb": path.stat().st_size / 1e9,
        "file_modified": pd.Timestamp(path.stat().st_mtime, unit="s").strftime("%Y-%m-%d %H:%M"),
        "prefix": meta.get("run", {}).get("prefix"),
        "solver": solver.get("name"), "solver_options": solver.get("options"),
        "bar_conv_tol": options.get("BarConvTol"), "bar_homogeneous": options.get("BarHomogeneous"),
        "snapshots": len(n.snapshots), "resolution_h": float(weights(n).iloc[0]),
        "weighted_hours": float(weights(n).sum()), "objective_bn_eur": float(n.objective) / 1e9,
        "meta_fixed_co2_price": fixed.get("price_eur_per_tco2"),
        "meta_net_emissions_mt": (fixed.get("net_atmospheric_emissions_tco2") or np.nan) / 1e6,
        "co2_store_marginal_cost": float(n.stores.at[CO2_ATMOSPHERE, "marginal_cost"]),
        "bev_dsm_setting": json.dumps({key: value for key, value in sector.items() if "bev" in key.lower()},
                                      default=str),
        # Demand-side flexibility actually present in Germany, to check it is identical across cases.
        "de_ev_battery_gwh": float(nominal(n.stores[n.stores.carrier.eq("EV battery")
                                                    & n.stores.index.str.startswith("DE")], "e_nom").sum()) / 1e3,
        "de_bev_charger_gw": float(nominal(n.links[n.links.carrier.eq("BEV charger")
                                                   & n.links.index.str.startswith("DE")], "p_nom").sum()) / 1e3,
        "phs_efficiency_dispatch": float(n.storage_units.loc[n.storage_units.carrier.eq("PHS"),
                                                             "efficiency_dispatch"].mean()),
        "generator_dispatch_nan": int(n.generators_t.p.isna().to_numpy().sum()),
        "price_nan": int(n.buses_t.marginal_price.isna().to_numpy().sum()),
    }


def extract_case(case, flexibility=None, log=print):
    """Open one solved 2035 network and return every table the thesis notebooks use."""
    import pypsa

    logging.disable(logging.WARNING)
    spec = CASES[case]
    log(f"[{case}] loading {Path(spec['path']).relative_to(REPO).as_posix()}")
    n = pypsa.Network(spec["path"])
    out = {"info": run_info(n, case, spec)}

    storage = [storage_metrics(n, technology) for technology in STORAGE_TECHS]
    storage.append(phs_metrics(n))
    for technology in ["Utility Li-ion", "Home battery"]:
        row = storage_metrics(n, technology, "non-DE")
        row["technology"] = f"{technology} (non-DE)"
        storage.append(row)
    out["storage"] = storage
    out["thermal"] = thermal_metrics(n).to_dict("records")
    out["conversion"] = conversion_metrics(n)

    prices, reference_price, hourly_demand = price_metrics(n)
    out["prices"] = prices
    out["renewables"] = renewable_metrics(n, prices["time_weighted_price_eur_mwh"])
    trade, trade_ts, neighbours = trade_metrics(n)
    out["trade"] = {**trade, **national_import_limit(n)}
    out["trade_by_neighbour"] = neighbours
    costs, cost_detail = cost_metrics(n)
    out["costs"] = costs
    out["cost_detail"] = cost_detail.to_dict("records")
    out["revenue"] = [storage_revenue_metrics(n, reference_price, technology)
                      for technology in ["Utility Li-ion", "Iron-air"]
                      if len(storage_indices(n, technology)[2])]
    grid, corridors, transfer = grid_metrics(n)
    out["grid"] = grid
    out["corridors"] = corridors.to_dict("records")
    out["storage_nodes"] = storage_by_node(n)
    out["manifest"] = nonde_nominal_manifest(n)

    # Per-snapshot series used by the operation, price, duration and Dunkelflaute figures.
    ts = pd.DataFrame(index=n.snapshots)
    ts["price_eur_mwh"] = reference_price
    ts["demand_gw"] = hourly_demand / 1e3
    gas = gas_dispatch_profile(n)
    for technology in GAS_TECHNOLOGIES:
        ts[f"{technology.lower().replace(' ', '_')}_gw"] = gas[technology]
    for technology, key in [("Utility Li-ion", "li_ion"), ("Iron-air", "iron_air"), ("A-CAES", "caes"),
                            ("Home battery", "home_battery")]:
        charge, discharge, soc, capacity = storage_series(n, technology)
        ts[f"{key}_charge_gw"] = charge
        ts[f"{key}_discharge_gw"] = discharge
        ts[f"{key}_soc_gwh"] = soc
        ts[f"{key}_soc_pct"] = 100 * soc / capacity if capacity else 0.0
    ts = ts.join(renewable_series(n))
    ts["net_imports_gw"] = trade_ts.net_imports_mw / 1e3
    ts["gross_imports_gw"] = trade_ts.imports_mw / 1e3
    ts["gross_exports_gw"] = trade_ts.exports_mw / 1e3
    ts["north_south_transfer_gw"] = transfer
    ts.index = snapshot_times(n)
    out["timeseries"] = ts
    out["balance"] = electricity_balance(n, trade_ts.net_imports_mw)

    if case in MERIT_ORDER_CASES:
        from thesis_merit_order import merit_order

        blocks, summary = merit_order(n, MERIT_ORDER_SNAPSHOT)
        out["merit_order_blocks"] = blocks.to_dict("records")
        out["merit_order_summary"] = summary

    run_flexibility = case in FLEXIBILITY_CASES if flexibility is None else flexibility
    if run_flexibility:
        needs, contributions = flexibility_decomposition(n)
        out["flexibility_needs"] = needs
        out["flexibility_contributions"] = contributions

    if case == "OPT":
        out["generation_nodes"] = generation_by_node(n)
        buses = n.buses[n.buses.carrier.eq("AC")]
        out["nodes"] = pd.DataFrame({"node": buses.index, "x": buses.x.to_numpy(), "y": buses.y.to_numpy(),
                                     "country": buses.country.to_numpy()}).to_dict("records")
    if spec["ldes"] == "A-CAES":
        caes = n.meta["electricity"]["storage_options"]["aCAES_RESC_continuous"]
        out["caes_potential"] = [{"node": node, "potential_twh": float(value)}
                                 for node, value in caes["site_output_capacities_twh"].items()]
        out["info"]["caes_potential_source"] = caes.get("source_geology", "")
    del n
    gc.collect()
    log(f"[{case}] done")
    return out


def extract_reference_years(log=print):
    """Capacity by role and annual balance of the reference for 2025, 2030 and 2035."""
    import pypsa

    logging.disable(logging.WARNING)
    roles, coincident, mix, storage = [], [], [], []
    for year, path in REFERENCE_YEARS.items():
        log(f"[reference {year}] loading {path.relative_to(REPO).as_posix()}")
        n = pypsa.Network(path)
        role_rows, peak = reference_roles(n, year)
        roles.extend(role_rows)
        coincident.append({"year": year, "coincident_flexible_withdrawal_gw": peak})
        mix.extend(annual_generation_mix(n, year))
        for technology in ["Utility Li-ion", "Home battery"]:
            storage.append({"year": year, **storage_metrics(n, technology)})
        storage.append({"year": year, **phs_metrics(n)})
        del n
        gc.collect()
    return {"reference_roles": roles, "reference_coincident": coincident,
            "reference_mix": mix, "reference_storage": storage}


def write_cache(results, reference):
    """Write the extracted tables of all cases to data/ (long format, one row per case and item)."""
    def stack(key):
        rows = []
        for case, result in results.items():
            value = result.get(key)
            if value is None:
                continue
            if isinstance(value, dict):
                rows.append({"case": case, **value})
            else:
                rows.extend({"case": case, **row} for row in value)
        return pd.DataFrame(rows)

    for key in ["info", "storage", "thermal", "conversion", "prices", "renewables", "trade",
                "trade_by_neighbour", "costs", "cost_detail", "revenue", "grid", "corridors",
                "storage_nodes", "flexibility_needs", "flexibility_contributions", "generation_nodes",
                "nodes", "caes_potential", "merit_order_blocks", "merit_order_summary"]:
        frame = stack(key)
        if not frame.empty:
            frame.to_csv(DATA_DIR / f"{key}.csv", index=False)
    for case, result in results.items():
        result["timeseries"].to_csv(DATA_DIR / "timeseries" / f"{case}.csv")
        result["balance"].to_csv(DATA_DIR / "balance" / f"{case}.csv")
    for key, rows in reference.items():
        pd.DataFrame(rows).to_csv(DATA_DIR / f"{key}.csv", index=False)
