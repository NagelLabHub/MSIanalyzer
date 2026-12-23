"""Figure of an engine v2 run: the measured lengths of every sample, one panel per sample."""
from __future__ import annotations

from typing import List, Optional, Tuple
from unicodedata import east_asian_width

import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from .report import units_text
from .units import unit_label

__all__ = ["plot_lengths"]

BAR, TOP_BAR = "#8fbcf0", "#1c5cab"              # all lengths, most common length
TEXT, MUTED, GRID, OUTLINE = "#191919", "#666666", "#e4e4e4", "#7a7a7a"
SHOWN_FROM = 1.0                                 # % of reads a length needs in one sample to widen the x axis
MIN_UNITS_SHOWN = 10                             # the x axis covers at least this many units
MAX_TICKS = 11
WIDTH, PANEL, HEAD, FOOT = 9.0, 1.7, 1.05, 1.0   # inches

# Fonts tried when the usual font of the figure lacks a character of a name: common ones of macOS, Windows and Linux
OTHER_FONTS = ("Arial Unicode MS", "Hiragino Sans GB", "PingFang SC", "PingFang HK", "Heiti TC", "STHeiti", "Songti SC",
               "Apple SD Gothic Neo", "Apple Symbols", "Microsoft YaHei", "SimHei", "SimSun", "Microsoft JhengHei", "Yu Gothic",
               "MS Gothic", "Malgun Gothic", "Nirmala UI", "Leelawadee UI", "Segoe UI", "Segoe UI Symbol", "Noto Sans CJK SC",
               "Noto Sans CJK TC", "Noto Sans CJK JP", "Noto Sans CJK KR", "Noto Sans SC", "Noto Sans TC", "Noto Sans JP",
               "Noto Sans KR", "Source Han Sans SC", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei", "Droid Sans Fallback",
               "Noto Sans", "FreeSans")


def _range(lengths, samples: List[str], ref_bp: int, k: int) -> Tuple[int, int]:
    """First and last length on the x axis: every length that matters in some sample, the reference, and some room."""
    wanted = [ref_bp]
    if len(lengths):
        share = lengths[[f"percent_{s}" for s in samples]].astype(float).max(axis=1)
        wanted += [int(bp) for bp in lengths["length_bp"][share >= SHOWN_FROM]]
    lo, hi = min(wanted) - k, max(wanted) + k
    spare = max(0, MIN_UNITS_SHOWN * k - (hi - lo))
    return max(0, lo - spare // 2), hi + spare - spare // 2


def _ticks(lo: int, hi: int, ref_bp: int, k: int) -> List[int]:
    """Lengths that differ from the reference by whole units, thinned out so that the labels fit."""
    step = k
    while (hi - lo) / step > MAX_TICKS:
        step += k
    return [bp for bp in range(ref_bp % step, hi + 1, step) if bp >= lo]


def _short(name: str, limit: int = 45) -> str:
    """The name, cut if it is too wide for the figure. Chinese, Japanese and Korean characters are twice as wide."""
    width = [2 if east_asian_width(c) in "WF" else 1 for c in name]
    if sum(width) <= limit:
        return name
    keep = 0
    while sum(width[:keep + 1]) <= limit - 3:
        keep += 1
    return name[:keep] + "..."


def _font_for(text: str) -> Optional[dict]:
    """Font options that can show every character of a name: {} for the usual font, None if no font was found."""
    for family in (None, *OTHER_FONTS):
        try:
            # The chosen file depends on the weight, so the bold font is looked up, as it is used for the names.
            wanted = font_manager.FontProperties(family=family, weight="bold")
            path = font_manager.findfont(wanted, fallback_to_default=family is None, rebuild_if_missing=False)
            font = font_manager.get_font(path)
        except (ValueError, OSError, RuntimeError):          # not on this computer, or a font file that cannot be read
            continue
        if all(font.get_char_index(ord(c)) for c in text if not c.isspace()):
            return {} if family is None else {"fontfamily": family}
    return None


def _titles(samples: List[str]) -> List[Tuple[str, dict]]:
    """(title, font options) for every sample. A name that no font can show becomes "Sample 1", "Sample 2", ..."""
    fonts = [_font_for(name) for name in samples]
    unknown = [name for name, font in zip(samples, fonts) if font is None]
    if unknown:
        print(f"ℹ️  The figure cannot show {', '.join(unknown)}: no font with these characters was found on this computer. The "
              'figure uses "Sample 1", "Sample 2", ... instead, in the order of the tables. The tables keep the names. Names '
              "in Latin letters always work.")
    return [(f"Sample {i}", {}) if font is None else (_short(name), font)
            for i, (name, font) in enumerate(zip(samples, fonts), 1)]


def plot_lengths(lengths, samples_table, design, settings, path_without_ending) -> List[str]:
    """Draw the figure and save it as .png and .svg. Returns the two file names."""
    samples = list(samples_table["sample"])
    k, ref_bp, first = len(design.motif_used), design.ref_tract_bp, samples[0]
    lo, hi = _range(lengths, samples, ref_bp, k)
    x = np.arange(lo, hi + 1)
    # % of reads at every length of the axis, per sample
    share = {s: lengths.set_index("length_bp")[f"percent_{s}"].astype(float).reindex(x).fillna(0).to_numpy() for s in samples}
    highest = max((v.max() for v in share.values()), default=0) or 1

    height = HEAD + PANEL * len(samples) + FOOT
    fig = Figure(figsize=(WIDTH, height), facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(samples), 1, sharex=True, sharey=True, squeeze=False)[:, 0]
    fig.subplots_adjust(left=0.08, right=0.98, top=1 - HEAD / height, bottom=FOOT / height, hspace=0.42)

    for ax, (title, font), row in zip(axes, _titles(samples), samples_table.itertuples(index=False)):
        y, top = share[row.sample], None if row.measured_reads == 0 else int(row.most_common_bp)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.axvline(ref_bp, color=MUTED, linewidth=1.3, linestyle=(0, (5, 3)), zorder=1)
        ax.bar(x, y, width=0.8, color=[TOP_BAR if bp == top else BAR for bp in x], zorder=2)
        if row.sample != first and top is not None:
            ax.stairs(share[first], np.arange(lo, hi + 2) - 0.5, color=OUTLINE, linewidth=1.0, zorder=3)
        if top is not None:
            peak = max(y[top - lo], share[first][top - lo] if row.sample != first else 0)
            ax.annotate(f"{top} bp", (top, peak), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=9.5, fontweight="bold", color=TEXT, zorder=5,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
        else:
            ax.text(0.5, 0.45, "no measured reads", transform=ax.transAxes, ha="center", color=MUTED, fontsize=10, zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=3))

        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=TEXT, pad=5, parse_math=False, **font)
        info = f"{row.measured_reads:,} of {row.total_reads:,} reads measured"
        outside = row.measured_reads - _reads_between(lengths, row.sample, lo, hi)
        if 0 < row.measured_reads < settings.min_depth:
            info = f"low depth: {info}"
        if outside:
            info += f", {outside:,} of them outside this range"
        ax.set_title(info, loc="right", fontsize=9, color=MUTED, pad=5)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(OUTLINE)
        ax.tick_params(axis="both", length=0, labelsize=9, colors=MUTED)
        ax.tick_params(axis="x", length=3)
        ax.yaxis.set_major_locator(MaxNLocator(3, integer=True))

    axes[0].set_xlim(lo - 0.7, hi + 0.7)
    axes[0].set_ylim(0, highest * 1.28)
    ticks = _ticks(lo, hi, ref_bp, k)
    axes[-1].set_xticks(ticks, [f"{bp}\n{unit_label(bp, k)}" for bp in ticks])
    axes[-1].set_xlabel(f"Repeat length: top line in bp, second line in units of {design.motif_used}", fontsize=10, color=TEXT,
                        labelpad=6)
    middle = (FOOT + PANEL * len(samples) / 2) / height
    fig.text(0.012, middle, "% of measured reads", rotation=90, va="center", ha="left", fontsize=10, color=TEXT)

    headline = f"{_short(design.marker, 60)}: repeat length in every sample"
    font = _font_for(headline)
    fig.text(0.08, 1 - 0.28 / height, "Repeat length in every sample" if font is None else headline, fontsize=13,
             fontweight="bold", color=TEXT, va="center", parse_math=False, **(font or {}))
    keys = [Patch(color=TOP_BAR, label="most common length"), Patch(color=BAR, label="other lengths"),
            Line2D([], [], color=MUTED, linewidth=1.3, linestyle=(0, (5, 3)),
                   label=f"reference ({ref_bp} bp, {units_text(ref_bp, k)})")]
    if len(samples) > 1:
        keys.append(Line2D([], [], color=OUTLINE, linewidth=1.0, label="first sample"))
    fig.legend(handles=keys, loc="center left", bbox_to_anchor=(0.072, 1 - 0.6 / height), ncol=len(keys), frameon=False,
               fontsize=9, handlelength=1.6, columnspacing=1.6, labelcolor=MUTED, borderpad=0)
    fig.text(0.98, 0.12 / height, "Lengths only: no genotype and no stable/unstable call.", ha="right", va="bottom", fontsize=8,
             color=MUTED)

    files = []
    for ending, options in ((".png", {"dpi": min(200, int(60000 / height))}), (".svg", {})):
        path = f"{path_without_ending}{ending}"
        fig.savefig(path, **options)
        files.append(path)
    return files


def _reads_between(lengths, sample: str, lo: int, hi: int) -> int:
    inside = lengths["length_bp"].between(lo, hi) if len(lengths) else []
    return int(lengths.loc[inside, f"reads_{sample}"].sum()) if len(lengths) else 0
