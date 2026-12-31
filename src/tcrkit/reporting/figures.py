"""Headless SVG views of input quality and checked CSV statistics."""
import re
from collections.abc import Iterator
from io import BytesIO
from math import log1p

from matplotlib import rc_context
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory

from tcrkit.reporting.embeddings import Projection

# A nine-unit canvas spans 183 mm.
WIDTH = 183 / 25.4
UNIT = WIDTH / 9
DETAIL_SIZE = 7.2
INK = "#14273b"
MUTED = "#405668"
DARK_BLUE = "#155273"
LIGHT_BLUE = "#88b7d4"
SPLIT_COLORS = {"train": "#4477aa", "internal_test": "#228b83", "external_test": "#aa6699"}
LABEL_COLORS = {"positive": "#12658b", "presumed_negative": "#ca5a29"}
GRID = "#e6edf1"
EMPTY = "No available data"
SPLIT_LABELS = {"train": "Train", "internal_test": "Internal", "external_test": "External"}
FIELDS = {"cdr3b": "CDR3β", "epitope": "Epitope"}
HEAT = LinearSegmentedColormap.from_list("share", ["#f2f6f8", "#81bed0", DARK_BLUE])
STEPS = {
    "label": "Non-positive label",
    "cdr3_invalid": "Invalid CDR3β",
    "epitope_invalid": "Invalid epitope",
    "multi_target": "Multiple targets",
    "species": "Species exclusion",
    "cdr3_length": "CDR3β length",
    "epitope_length": "Epitope length",
    "hla": "Unverified target HLA",
    "conflict": "Label conflict",
    "duplicate_triplet": "Duplicate triplet",
}


def ratio(count: int, total: int) -> str:
    if not total:
        return EMPTY
    return f"{count:,} / {total:,} ({count / total:.2%})"


def _canvas(height: float, width: float = 9) -> Figure:
    return Figure(figsize=(width * UNIT, height * UNIT))


def _figure(title: str, caption: str, count: int, total: int, height: float) -> Figure:
    fig = _canvas(height)
    fig.text(.03, 1 - .32 / height, title, fontsize=11, weight="bold")
    fig.text(.03, 1 - .58 / height, caption, color=MUTED)
    if total:
        fig.text(.97, 1 - .32 / height, ratio(count, total), ha="right",
                 color=DARK_BLUE, fontsize=10, weight="bold")
    else:
        fig.text(.5, .38, EMPTY, ha="center", color=MUTED)
    return fig


def _cdr3_lengths(stats: dict, mapped: bool) -> Figure:
    low, high = stats["task_range"]
    label = "Human input rows with valid CDR3β" if mapped else "Valid input rows"
    groups = [(label, stats["valid_input"], LIGHT_BLUE),
              ("Eligible positive triplets", stats["eligible_positives"], DARK_BLUE)]
    fig = _canvas(3.6)
    fig.text(.03, .91, "CDR3β length by group", fontsize=11, weight="bold")
    counts = stats["valid_input"]["counts"]
    if not counts:
        fig.text(.5, .52, EMPTY, color=MUTED, ha="center")
        fig.text(.5, .43, f"{label} and eligible positive triplets", color=MUTED, ha="center")
        return fig

    # Both profiles share the observed categories, even when only one group has data.
    lengths = sorted(counts, key=int)
    ax = fig.add_axes([.095, .19, .88, .56])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    within = [i for i, k in enumerate(lengths) if low <= int(k) <= high]
    if within:
        ax.axvspan(within[0] - .5, within[-1] + .5, color="#edf4f9", linewidth=0, zorder=0)
    note = f"Shaded range  ·  {low}–{high} aa" if within else f"No lengths in {low}–{high} aa"
    below = sum(n for k, n in counts.items() if int(k) < low)
    above = sum(n for k, n in counts.items() if int(k) > high)
    if below or above:
        note += f"     Input rows below  {below:,}  ·  above  {above:,}"
    fig.text(.97, .91, note, color=MUTED, ha="right")
    handles = []
    paired = all(d["denominator"] for _, d, _ in groups)
    for j, (name, profile, color) in enumerate(groups):
        if not profile["denominator"]:
            handles.append(Rectangle((0, 0), 0, 0, color="none", label=f"{name}  ·  {EMPTY}"))
            continue
        offset = (j - .5) * .42 if paired else 0
        values = [100 * profile["fractions"][k] for k in lengths]
        bars = ax.bar([i + offset for i in range(len(lengths))], values, width=.38, color=color,
                      label=f"{name} (n = {profile['denominator']:,})")
        handles.append(bars)
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=2,
              frameon=False, handlelength=1.4)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Share within group (%)")
    stride = (len(lengths) + 31) // 32
    ticks = list(range(0, len(lengths), stride))
    ax.set_xticks(ticks, [lengths[i] for i in ticks])
    margin = max(.6, (4 - len(lengths)) / 2)
    ax.set_xlim(-margin, len(lengths) - 1 + margin)
    ax.set_xlabel("Normalized CDR3β length (aa)", labelpad=6)
    return fig


def _epitope_lengths(stats: dict) -> Figure:
    target = stats["task_length"]
    title = f"Epitope length  ·  {target}-mers among valid rows"
    caption = "Each valid epitope counts once per input row before filtering."
    if stats["in_range"]:
        caption += f" The dark bar marks {target}-mers."
    elif stats["valid_rows"]:
        caption += f" No {target}-mers observed."
    fig = _figure(title, caption, stats["in_range"], stats["valid_rows"], 3.6)
    if not stats["valid_rows"]:
        return fig

    # Use observed categories so a single very long sequence cannot stretch the axis.
    lengths = sorted(map(int, stats["counts"]))
    ax = fig.add_axes([.125, .20, .85, .56])
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.yaxis.set_major_formatter("{x:,.0f}")
    for i, length in enumerate(lengths):
        if length == target:
            ax.axvspan(i - .48, i + .48, color="#edf4f9", linewidth=0, zorder=0)
    values = [stats["counts"][str(k)] for k in lengths]
    bars = ax.bar(range(len(lengths)), values, width=.56, label="Input", color=LIGHT_BLUE)
    for bar, k in zip(bars, lengths, strict=True):
        if k == target:
            bar.set_color(DARK_BLUE)
    if len(lengths) <= 10:
        ax.grid(False, axis="y")
        ax.bar_label(bars, labels=[f"{v:,}" for v in values], padding=3, fontsize=DETAIL_SIZE)
    else:
        ax.grid(axis="y", color=GRID)
    stride = (len(lengths) + 23) // 24
    ticks = [i for i, k in enumerate(lengths) if i % stride == 0 or k == target]
    ax.set_xticks(ticks, [str(lengths[i]) for i in ticks])
    ax.set_xlim(-.75, len(lengths) - .25)
    ax.set_ylim(bottom=0, top=ax.get_ylim()[1] * 1.18)
    ax.set_ylabel("Input rows")
    ax.set_xlabel("Observed epitope length (aa)", labelpad=6)
    return fig


def _rows(fig: Figure, rows: list[tuple[str, int]], total: int, excluded: list[int] | None = None) -> None:
    """A common scale from zero to the stated denominator for every row."""
    height = fig.get_figheight() / UNIT
    if excluded is None:
        left, right = .20, .73
        headers = [(.85, "Rows"), (.97, "Of verified")]
    else:
        left, right = .23, .58
        headers = [(.71, "First excluded"), (.85, "Remaining"), (.97, "Of input")]
    for x, title in headers:
        fig.text(x, 1 - .90 / height, title, ha="right", weight="bold")
    ax = fig.add_axes([left, .12 / height, right - left, 1 - 1.12 / height])
    ax.set_axis_off()
    ax.set_xlim(0, total)
    ax.set_ylim(len(rows) - .5, -.5)
    ax.barh(range(len(rows)), [total] * len(rows), height=.56, color=GRID)
    ax.barh(range(len(rows)), [n for _, n in rows], height=.56, color=DARK_BLUE)
    # Match column headers in figure coordinates and bar centres in data coordinates.
    transform = blended_transform_factory(fig.transFigure, ax.transData)
    for i, (label, count) in enumerate(rows):
        ax.text(left - .018, i, label, va="center", ha="right", transform=transform)
        values = [f"{count:,}", f"{count / total:.2%}"]
        if excluded is not None:
            values.insert(0, f"{excluded[i - 1]:,}" if i else "–")
        for (x, _), value in zip(headers, values, strict=True):
            ax.text(x, i, value, va="center", ha="right", transform=transform)


def _hla(stats: dict) -> Figure:
    total = stats["valid_rows"]
    rows = [(a["allele"], a["count"]) for a in stats["top_15"]]
    caption = f"Allele shares among verified rows (n = {total:,})."
    if stats["other"]:
        rows.append(("Other alleles", stats["other"]))
        caption += " The last bar combines all alleles outside the top 15."
    elif not total:
        caption = "No verified rows for allele or locus shares."
    fig = _figure("Two-field HLA coverage  ·  verified / input", caption,
                  total, stats["input_rows"], 1 + .34 * max(3, len(rows)))
    if rows:
        _rows(fig, rows, total)
    else:
        fig.text(.5, .32, EMPTY, ha="center", color=MUTED)
    return fig


def _flow(stats: dict) -> Figure:
    total = stats["input_rows"]
    fig = _figure("Eligible positive triplets  ·  input yield",
                  "Bars show the share of input rows remaining. Each row leaves at its first exclusion.",
                  stats["positive_triplets"], total, 4.7)
    rows = [("User input", total)]
    rows.extend((STEPS[step["step"]], step["remaining"]) for step in stats["steps"])
    _rows(fig, rows, total, [step["excluded"] for step in stats["steps"]])
    return fig


def _split_summary(stats: dict) -> Figure:
    total = stats["total_positives"]
    fig = _canvas(4)
    fig.text(.03, .91, "Positive triplets by split", fontsize=11, weight="bold")
    fig.text(.03, .84, f"Bars show each split’s share of {total:,} positives. Vertical lines mark the targets.",
             color=MUTED)
    positions = (.73, .85, .97)
    for x, title in zip(positions, ("Positives", "Actual", "Target"), strict=True):
        fig.text(x, .755, title, ha="right", weight="bold")
    ax = fig.add_axes([.15, .45, .45, .27])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(2.5, -.5)
    columns = [("Positives", "positives"), ("Presumed neg.", "presumed_negatives"),
               ("Total rows", "rows"), ("CDR3β", "distinct_cdr3b"), ("Epitopes", "distinct_epitopes"),
               ("HLA", "distinct_hla")]
    exported = sum(group["rows"] for group in stats["splits"].values())
    fig.text(.03, .39, f"Exported rows  ·  {exported:,}", weight="bold")
    fig.text(.62, .39, "Distinct values across both labels", weight="bold")
    for j, (title, _) in enumerate(columns):
        fig.text(.28 + .137 * j, .31, title, ha="right", color=MUTED)
    transform = blended_transform_factory(fig.transFigure, ax.transData)
    for i, (name, split) in enumerate(stats["splits"].items()):
        target = split["target_share"]
        ax.barh(i, 1, height=.48, color=GRID)
        ax.barh(i, split["positive_share"] or 0, height=.48, color=SPLIT_COLORS[name])
        ax.vlines(target, i - .34, i + .34, color=INK, linewidth=1.2)
        ax.text(.03, i, SPLIT_LABELS[name], va="center", color=SPLIT_COLORS[name], weight="bold",
                transform=transform)
        actual = f"{split['positive_share']:.2%}" if total else EMPTY
        for x, value in zip(positions, (f"{split['positives']:,}", actual, f"{target:.2%}"), strict=True):
            ax.text(x, i, value, va="center", ha="right", transform=transform)
        y = .23 - .085 * i
        fig.text(.03, y, SPLIT_LABELS[name], color=SPLIT_COLORS[name], weight="bold")
        for j, (_, key) in enumerate(columns):
            fig.text(.28 + .137 * j, y, f"{split[key]:,}", ha="right")
    return fig


def _abundance(stats: dict) -> Figure:
    fig = _canvas(4.9)
    fig.text(.03, .93, "Epitope rank and abundance across HLA alleles", fontsize=11, weight="bold")
    ax = fig.add_axes([.105, .36, .86, .51])
    ax.set(xscale="log", yscale="log", xlabel="Epitope rank within split (log scale)",
           ylabel="Positive triplets per epitope (log scale)")
    ax.minorticks_off()
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)

    # Make the legend double as the row labels for the concentration measures.
    columns = [(.44, "Top 1 / positives", "top_1"), (.70, "Top 10 / positives", "top_10"),
               (.97, "Singletons / epitopes", "singletons")]
    for x, title, _ in columns:
        fig.text(x, .20, title, ha="right", color=MUTED)
    styles = [("-", "o", 8), ("--", "s", 4.5), (":", "^", 3)]
    for i, (name, group) in enumerate(stats.items()):
        color = SPLIT_COLORS[name]
        ls, marker, size = styles[i]
        # Nested markers keep coincident endpoints visible, even at a single rank.
        style = dict(color=color, linestyle=ls, linewidth=1.4, marker=marker,
                     markersize=size, markerfacecolor="none" if i < 2 else color)
        y = .145 - .055 * i
        fig.add_artist(Line2D([.03, .065, .10], [y] * 3, markevery=[1], transform=fig.transFigure, **style))
        fig.text(.115, y, SPLIT_LABELS[name], color=color, weight="bold", va="center")
        for x, _, key in columns:
            metric = group[key]
            fig.text(x, y, ratio(metric["count"], metric["denominator"]), ha="right", va="center")

        hist = group["distribution"]
        values = [int(k) for k in sorted(hist, key=int, reverse=True) for _ in range(hist[k])]
        if values:
            line, = ax.step(range(1, len(values) + 1), values, where="post", gid=name,
                            markevery=[0, -1] if len(values) > 1 else [0], **style)
            # Keep every rank and small change in the exported long tail.
            line.get_path().should_simplify = False

    max_rank = max(g["distinct_epitopes"] for g in stats.values())
    max_count = max((int(k) for g in stats.values() for k in g["distribution"]), default=1)
    for axis, maximum, dense_limit in [(ax.xaxis, max_rank, 10000), (ax.yaxis, max_count, 100)]:
        factors = (1, 2, 5) if maximum <= dense_limit else (1,)
        ticks = [m * 10**j for j in range(len(str(maximum))) for m in factors if m * 10**j <= maximum]
        if maximum <= 5:
            ticks = range(1, maximum + 1)
        axis.set_ticks(ticks, [f"{k:,}" for k in ticks])
    # Keep the unit tick in view even if no split has a singleton.
    ax.update_datalim([(1, 1)])
    ax.margins(x=.04, y=.08)
    return fig


def _sequence_figure(title, caption, references, width, body_height):
    labels = SPLIT_LABELS.copy()
    legend = []
    for i, (key, file) in enumerate(references.items(), 1):
        labels[key] = f"Ref {i}"
        # Keep the reference number with the filename, even for long unbroken names.
        entry = f"Ref {i} · {file['filename']}"
        legend.extend(entry[j:j + 62] for j in range(0, len(entry), 62))
    height = body_height + .23 * len(legend) + .15
    fig = _canvas(height, width)
    fig.text(.03, 1 - .32 / height, title, fontsize=11, weight="bold")
    fig.text(.03, 1 - .58 / height, caption, color=MUTED)
    for i, line in enumerate(legend):
        fig.text(.03, 1 - (body_height + .23 * (i + 1)) / height, line,
                 color=MUTED, fontsize=DETAIL_SIZE, parse_math=False)
    return fig, labels


def _cell(ax, x, y, value, text, key):
    ax.add_patch(Rectangle((x - .5, y - .5), 1, 1, facecolor=HEAT(float(value)),
                           edgecolor="white", linewidth=.8))
    # Midtones in HEAT need black before the background is dark enough for white.
    color = INK if value < .68 else "black" if value < .8 else "white"
    ax.text(x, y, text, ha="center", va="center", fontsize=DETAIL_SIZE, color=color, gid=key)


def _sequence_overlap(stats: dict) -> Figure:
    size = len(stats["cdr3b"]["intersection"])
    width = max(9, 2.3 + 1.1 * size)
    fig, labels = _sequence_figure(
        "Distinct shared sequences",
        "Diagonals show set sizes. Darker cells indicate more exact matches on a separate log(1 + count) scale per panel.",
        stats["references"], width, 1.5 + .44 * size)
    height = fig.get_figheight() / UNIT
    for i, (field, title) in enumerate(FIELDS.items()):
        matrix = stats[field]["intersection"]
        peak = max(matrix[k][k] for k in matrix) or 1
        left = i * .5 + .93 / width
        ax = fig.add_axes([left, 1 - (1.36 + .44 * size) / height,
                           .5 - 1.12 / width, .44 * size / height])
        ax.set_xlim(-.5, size - .5)
        ax.set_ylim(size - .5, -.5)
        ax.set_xticks(range(size), labels.values(), fontsize=DETAIL_SIZE)
        ax.xaxis.tick_top()
        ax.set_yticks(range(size), labels.values(), fontsize=DETAIL_SIZE)
        for ticks in (ax.get_xticklabels(), ax.get_yticklabels()):
            for tick, key in zip(ticks, labels, strict=True):
                tick.set_color(SPLIT_COLORS.get(key, MUTED))
        ax.set_title(f"{'ab'[i]}   {title}   ·   0–{peak:,}", weight="bold", pad=8, color=INK)
        for y, left_key in enumerate(matrix):
            for x, right_key in enumerate(matrix):
                count = matrix[left_key][right_key]
                _cell(ax, x, y, log1p(count) / log1p(peak), f"{count:,}",
                      f"{field}-{left_key}-{right_key}")
    return fig


def _nearest_distance(stats: dict, references: dict) -> Figure:
    bins = {field: sorted({int(d) for targets in groups.values()
                           for hist in targets.values() for d in hist["counts"]})
            for field, groups in stats.items()}
    width = max(9, 2.75 + .68 * max(map(len, bins.values())))
    rows = 2 * (1 + len(references))
    panel = .76 + .49 * rows
    fig, labels = _sequence_figure(
        "Nearest Levenshtein distance",
        "n = distinct test queries with a comparable target. Darker cells indicate a larger share of n (0–100%).",
        references, width, .75 + 2 * panel)
    height = fig.get_figheight() / UNIT
    for i, (field, title) in enumerate(FIELDS.items()):
        top = .75 + i * panel
        fig.text(.03, 1 - (top + .15) / height, f"{'ab'[i]}   {title}", fontsize=9, weight="bold")
        fig.text(.5 + 1.125 / width, 1 - (top + .15) / height, "Minimum edits", ha="center", color=MUTED)
        fig.text(.03, 1 - (top + .43) / height, "Query → Target", color=MUTED)
        fig.text(2.38 / width, 1 - (top + .43) / height, "n", ha="right", color=MUTED)
        ax = fig.add_axes([2.5 / width, 1 - (top + .54 + .49 * rows) / height,
                           1 - 2.75 / width, .49 * rows / height])
        ax.set_xlim(-.5, len(bins[field]) - .5)
        ax.set_ylim(rows - .5, -.5)
        ax.set_xticks(range(len(bins[field])), [str(d) for d in bins[field]])
        ax.xaxis.tick_top()
        ax.set_yticks([])
        y = 0
        for query, targets in stats[field].items():
            for target, hist in targets.items():
                n = hist["denominator"]
                ax.text(-2.23 / (width - 2.75), y, f"{labels[query]} → {labels[target]}",
                        va="center", transform=ax.get_yaxis_transform())
                ax.text(-.12 / (width - 2.75), y, f"{n:,}", ha="right", va="center",
                        transform=ax.get_yaxis_transform())
                if n:
                    for x, d in enumerate(bins[field]):
                        count = hist["counts"].get(str(d), 0)
                        share = count / n
                        _cell(ax, x, y, share, f"{count:,}\n{share:.2%}", f"{field}-{query}-{target}-{d}")
                else:
                    ax.text(.5, y, "No comparable target", ha="center", va="center",
                            color=MUTED, transform=ax.get_yaxis_transform())
                y += 1
    return fig


def _donor_shares(stats: dict, *, reuse: bool) -> Figure:
    """Align each tier or observed use count across the three splits."""
    if reuse:
        title = "Uses per distinct donor CDR3β"
        caption = "Darker cells indicate a larger share of distinct donors used in the split’s presumed negatives (0–100%)."
        groups = {name: group["distribution"] for name, group in stats.items()}
        prefix = "uses"
    else:
        title = "Donor tiers by split"
        caption = "Darker cells indicate a larger share of presumed negative rows in the split (0–100%). Repeat uses count each time."
        groups = stats
        prefix = "tier"
    bins = sorted({int(k) for group in groups.values() for k in group["counts"]})
    height = 1.3 + .42 * len(bins) + (.85 if reuse else 0)
    fig = _canvas(height)
    fig.text(.03, 1 - .32 / height, title, fontsize=11, weight="bold")
    fig.text(.03, 1 - .58 / height, caption, color=MUTED)
    ax = fig.add_axes([.205, 1 - (1.1 + .42 * len(bins)) / height, .77, .42 * len(bins) / height])
    ax.set_xlim(-.5, 2.5)
    ax.set_ylim(len(bins) - .5, -.5)
    ax.set_axis_off()
    for y, k in enumerate(bins):
        label = f"{k:,} use" + ("s" if k != 1 else "") if reuse else f"Tier {k}"
        ax.text(-1.18, y, label, va="center")
    for x, (name, hist) in enumerate(groups.items()):
        center = .205 + (x + .5) * .77 / 3
        fig.text(center, 1 - .95 / height, SPLIT_LABELS[name], ha="center",
                 color=SPLIT_COLORS[name], weight="bold")
        total = hist["denominator"]
        for y, k in enumerate(bins):
            count = hist["counts"].get(str(k), 0)
            _cell(ax, x, y, count / total if total else 0, ratio(count, total),
                  f"{prefix}-{name}-{k}")
        if reuse:
            overlap = stats[name]["positive_overlap"]
            maximum = stats[name]["max_uses"]
            fig.text(center, .61 / height, f"{maximum:,}" if maximum else EMPTY,
                     ha="center", gid=f"max-{name}")
            fig.text(center, .26 / height, ratio(overlap["count"], total),
                     ha="center", gid=f"overlap-{name}", fontsize=DETAIL_SIZE)
    if reuse:
        fig.text(.03, .61 / height, "Maximum uses", color=MUTED)
        fig.text(.03, .26 / height, "Also positive in split", color=MUTED)
    return fig


def _label_lengths(stats: dict, task_range: list[int]) -> Figure:
    low, high = task_range
    lengths = range(low, high + 1)
    fig = _canvas(4.6)
    fig.text(.03, .92, "CDR3β length by label", fontsize=11, weight="bold")
    fig.text(.03, .85, "Percentages use rows within each split and label. Each use of a donor counts once.",
             color=MUTED)
    axes = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(left=.085, right=.97, bottom=.21, top=.73, wspace=.15)
    blue, orange = LABEL_COLORS["positive"], LABEL_COLORS["presumed_negative"]
    peak = 0
    identical = []
    for ax, (name, label) in zip(axes, SPLIT_LABELS.items(), strict=True):
        group = stats[name]
        # The checked CSVs have one presumed negative for every positive.
        n = group["positive"]["denominator"]
        positive = [100 * group["positive"]["fractions"].get(str(k), 0) for k in lengths]
        negative = [100 * group["presumed_negative"]["fractions"].get(str(k), 0) for k in lengths]
        peak = max(peak, max(positive), max(negative))
        if positive == negative:
            identical.append(label)
        ax.set_title(label, loc="left", color=SPLIT_COLORS[name])
        ax.set_title(f"Rows per label  ·  {n:,}", loc="right", color=MUTED,
                     fontsize=DETAIL_SIZE, weight="normal")
        ax.set_xticks(lengths)
        ax.set_xlim(low - .6, high + .6)
        ax.spines[["top", "right"]].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set(linewidth=.6, color=MUTED, zorder=1)
        ax.tick_params(length=2.2, width=.6, pad=3, colors=INK)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID)
        ax.plot(lengths, positive, color=blue, linewidth=1.5, gid=f"{name}-positive")
        rings, = ax.plot(lengths, negative, color=orange, linestyle=(0, (3, 2)), marker="o",
                         markersize=5.2, markeredgewidth=.95, markerfacecolor="white",
                         clip_on=False, gid=f"{name}-presumed_negative")
        # Keep both marks whole at zero and draw coincident centres above the rings.
        ax.scatter(lengths, positive, s=2.7**2, color=blue, linewidths=0, zorder=3,
                   clip_on=False, gid=f"{name}-dots")
    axes[0].set_ylim(0, 1.06 * peak)
    axes[0].yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    axes[0].set_ylabel("Frequency (%)", color=INK)
    fig.text(.53, .10, "CDR3β length (aa)", ha="center")
    dot = Line2D([], [], color=blue, linewidth=1.5, marker="o", markersize=2.7, markeredgewidth=0)
    fig.legend([dot, rings], ["Positive", "Presumed negative"], ncol=2, frameon=False,
               loc="center right", bbox_to_anchor=(.98, .935))
    if identical:
        fig.text(.03, .035, "Both labels have identical counts at every length  ·  " + ", ".join(identical),
                 color=MUTED)
    return fig


def umap_figure(field: str, projection: Projection) -> Figure:
    """Use one coordinate system for the union and each split highlight."""
    info, xy = projection.summary, projection.coordinates
    title = f"{FIELDS[field]} UMAP"
    if xy is None:
        fig = _canvas(1.45)
        fig.text(.03, .65, title, fontsize=11, weight="bold")
        fig.text(.03, .32, info["reason"], color=MUTED)
        return fig

    n = len(xy)
    fig = _canvas(7.5)
    fig.text(.03, .95, title, fontsize=11, weight="bold")
    fig.text(.97, .95, f"{n:,} distinct sequences", ha="right", color=DARK_BLUE, weight="bold")
    fig.text(.03, .915, "Each point represents one exported sequence. Grey points belong to other splits.",
             color=MUTED)
    axes = fig.subplots(2, 2, sharex=True, sharey=True).ravel()
    fig.subplots_adjust(left=.08, right=.97, bottom=.09, top=.79, hspace=.3, wspace=.12)
    fig.supxlabel("UMAP 1", fontsize=8, color=MUTED)
    fig.supylabel("UMAP 2", fontsize=8, color=MUTED)
    # Adjust marker area for crowded panels without thinning the data.
    scale = max(.18, min(2.5, (1000 / n) ** .5))
    is_epitope = field == "epitope"
    styles = {
        "train": (SPLIT_COLORS["train"], "o", 2.25 if is_epitope else 4.95, .68),
        "internal_test": (SPLIT_COLORS["internal_test"], "^", 3.22 if is_epitope else 10.35, .85),
        "external_test": (SPLIT_COLORS["external_test"], "s", 3.25 if is_epitope else 11.25, .9),
        "shared": ("#323a45", "D", 2.1 if is_epitope else 30, .95),
        "background": ("#b7c5cf", "o", 1.75 if is_epitope else 4.2, .55),
    }
    labels = dict(SPLIT_LABELS)
    if info["shared"]:
        labels["shared"] = "Shared"
    handles = [Line2D([], [], linestyle="none", marker=styles[key][1], color=styles[key][0],
                      label=label) for key, label in labels.items()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .904),
               ncol=len(handles), frameon=False, handletextpad=.2)

    def layer(ax, view, key, mask):
        if mask.any():
            color, marker, size, alpha = styles[key]
            ax.scatter(*xy[mask].T, s=size * scale, color=color, marker=marker, alpha=alpha,
                       linewidths=0, label=key, gid=f"{field}-{view}-{key}")

    axes[0].set_title(f"Overview  ·  {n:,} points")
    for name, mask in projection.members.items():
        layer(axes[0], "overview", name, mask & ~projection.shared)
    layer(axes[0], "overview", "shared", projection.shared)
    for ax, (name, mask) in zip(axes[1:], projection.members.items(), strict=True):
        ax.set_title(f"{SPLIT_LABELS[name]}  ·  {ratio(info['split_sizes'][name], n)}",
                     color=SPLIT_COLORS[name])
        layer(ax, name, "background", ~mask)
        layer(ax, name, name, mask)
    for ax in axes:
        ax.tick_params(labelsize=6.5)
        ax.margins(.07)
        ax.set_aspect("equal")
    # Expand the shorter dimension so equal units still fill the shared panel boxes.
    overview = axes[0]
    limits, box = overview.viewLim, overview.bbox
    units = max(limits.width / box.width, limits.height / box.height)
    x, y = limits.get_points().mean(axis=0)
    dx, dy = units * box.width / 2, units * box.height / 2
    overview.set(xlim=(x - dx, x + dx), ylim=(y - dy, y + dy))
    return fig


def _views(summary: dict, projections: dict[str, Projection] | None) -> Iterator[tuple[str, Figure]]:
    yield "cdr3_length", _cdr3_lengths(summary["cdr3_length"], summary["species"]["mapped"])
    yield "epitope_length", _epitope_lengths(summary["epitope_length"])
    yield "hla_distribution", _hla(summary["hla"])
    yield "cleaning_flow", _flow(summary["cleaning"])
    if summary["mode"] == "build":
        if projections is None:
            raise ValueError("Build figures require both UMAP projections.")
        yield "split_summary", _split_summary(summary["split_summary"])
        yield "epitope_abundance", _abundance(summary["epitope_abundance"])
        yield "sequence_overlap", _sequence_overlap(summary["sequence_overlap"])
        yield "nearest_distance", _nearest_distance(summary["nearest_distance"],
                                                    summary["sequence_overlap"]["references"])
        yield "donor_distribution", _donor_shares(summary["donor_distribution"], reuse=False)
        yield "donor_reuse", _donor_shares(summary["donor_reuse"], reuse=True)
        yield "positive_negative_cdr3_length", _label_lengths(
            summary["positive_negative_cdr3_length"], summary["cdr3_length"]["task_range"])
        yield "cdr3_umap", umap_figure("cdr3b", projections["cdr3b"])
        yield "epitope_umap", umap_figure("epitope", projections["epitope"])


def draw_figures(summary: dict, projections: dict[str, Projection] | None) -> Iterator[tuple[str, bytes]]:
    """Render selectable text without pyplot, a display server or a global backend switch."""
    with rc_context({"svg.fonttype": "none", "svg.hashsalt": "tcrkit", "font.size": 8,
                     "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white", "savefig.transparent": False,
                     "savefig.bbox": None, "grid.linewidth": .48, "lines.linewidth": 1,
                     "axes.titlesize": 9, "axes.titleweight": "bold", "axes.labelsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.linewidth": 0, "xtick.major.size": 0,
                     "ytick.major.size": 0, "text.usetex": False}):
        for name, fig in _views(summary, projections):
            stream = BytesIO()
            fig.savefig(stream, format="svg", metadata={"Date": None})
            yield name, _scope_svg(name, stream.getvalue())


def _scope_svg(name: str, svg: bytes) -> bytes:
    """Keep Matplotlib IDs unique when figures are combined in one document."""
    prefix = name.encode("ascii") + b"-"
    # Only rewrite markup. A reference filename in a text node can itself
    # contain strings like 'url(#...)'. Avoid a second DOM for full-size UMAPs.
    def scope(match):
        tag = match[0]
        return (tag.replace(b' id="', b' id="' + prefix)
                   .replace(b'href="#', b'href="#' + prefix)
                   .replace(b'url(#', b'url(#' + prefix))

    return re.sub(rb"<[^>]+>", scope, svg)
