"""Headless SVG views of input quality and checked CSV statistics."""
from collections.abc import Iterator
from io import BytesIO
from math import log1p
from textwrap import wrap

from matplotlib import rc_context
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

INK = "#19354a"
MUTED = "#526b80"
TEAL = "#08786f"
BLUE = "#6585af"
GRID = "#e6edf1"
EMPTY = "No available data"
SPLIT_LABELS = {"train": "Train", "internal_test": "Internal", "external_test": "External"}
FIELDS = {"cdr3b": "CDR3β", "epitope": "Epitope"}
HEAT = LinearSegmentedColormap.from_list("share", ["#f1f5f7", "#93d5cb", TEAL])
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


def _figure(title: str, caption: str, count: int, total: int, height: float) -> Figure:
    fig = Figure(figsize=(9, height))
    fig.text(.03, 1 - .32 / height, title, fontsize=14, weight="bold")
    fig.text(.03, 1 - .58 / height, caption, color=MUTED)
    if total:
        fig.text(.97, 1 - .32 / height, ratio(count, total), ha="right",
                 color=TEAL, fontsize=13, weight="bold")
    else:
        fig.text(.5, .38, EMPTY, ha="center", color=MUTED)
    return fig


def _lengths(stats: dict, *, receptor: bool) -> Figure:
    if receptor:
        low, high = stats["task_range"]
        title = f"CDR3β length  ·  {low}–{high} aa after padding"
        caption = "Valid user rows by length before and after padding. Shading marks the target range."
        series = [("Before", stats["before"], BLUE), ("After", stats["after"], TEAL)]
    else:
        low = high = stats["task_length"]
        title = f"Epitope length  ·  {low}-mers"
        caption = "Valid user rows by peptide length before filtering. Shading marks the target length."
        series = [("Input", stats["counts"], BLUE)]
    fig = _figure(title, caption, stats["in_range"], stats["valid_rows"], 3.6)
    if not stats["valid_rows"]:
        return fig

    # Use observed categories so a single very long sequence cannot stretch the axis.
    lengths = sorted({int(k) for _, counts, _ in series for k in counts})
    ax = fig.add_axes([.11, .20, .85, .51])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.yaxis.set_major_formatter("{x:,.0f}")
    for i, length in enumerate(lengths):
        if low <= length <= high:
            ax.axvspan(i - .48, i + .48, color="#def3eb", zorder=0)
    for j, (label, counts, color) in enumerate(series):
        values = [counts.get(str(k), 0) for k in lengths]
        bars = ax.bar([i + (j - .5) * .35 if receptor else i for i in range(len(lengths))],
                      values, width=.32 if receptor else .56, label=label, color=color)
        if not receptor:
            for bar, k in zip(bars, lengths, strict=True):
                if k == low:
                    bar.set_color(TEAL)
        if len(lengths) * len(series) <= 10:
            ax.bar_label(bars, labels=[f"{v:,}" if v else "" for v in values], padding=3, fontsize=9)
    if receptor:
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2, frameon=False, fontsize=9)
    stride = (len(lengths) + 15) // 16
    ticks = [i for i, k in enumerate(lengths) if i % stride == 0 or k in (low, high)]
    ax.set_xticks(ticks, [str(lengths[i]) for i in ticks])
    ax.set_xlim(-.75, len(lengths) - .25)
    ax.set_ylim(bottom=0, top=ax.get_ylim()[1] * 1.18)
    ax.set_xlabel("Observed length (amino acids)", labelpad=6)
    return fig


def _rows(fig: Figure, rows: list[tuple[str, int, str]], total: int) -> None:
    """A common scale from zero to the stated denominator for every row."""
    height = fig.get_figheight()
    ax = fig.add_axes([.30, .16 / height, .40, 1 - .92 / height])
    ax.set_axis_off()
    ax.set_xlim(0, total)
    ax.set_ylim(len(rows) - .5, -.5)
    ax.barh(range(len(rows)), [total] * len(rows), height=.56, color=GRID)
    ax.barh(range(len(rows)), [n for _, n, _ in rows], height=.56, color=TEAL)
    for i, (label, _, detail) in enumerate(rows):
        ax.text(-.675, i, label, va="center", transform=ax.get_yaxis_transform())
        ax.text(1.675, i, detail, va="center", ha="right", transform=ax.get_yaxis_transform())


def _hla(stats: dict) -> Figure:
    total = stats["valid_rows"]
    rows = [(a["allele"], a["count"], ratio(a["count"], total)) for a in stats["top_15"]]
    if stats["other"]:
        rows.append(("Other alleles", stats["other"], ratio(stats["other"], total)))
    fig = _figure("Verified two-field HLA  ·  input coverage",
                  "Top 15 alleles and remainder. Bar shares use verified user rows only.",
                  total, stats["input_rows"], 1 + .34 * max(3, len(rows)))
    if rows:
        _rows(fig, rows, total)
    else:
        fig.text(.5, .32, EMPTY, ha="center", color=MUTED)
    return fig


def _flow(stats: dict) -> Figure:
    total = stats["input_rows"]
    fig = _figure("Eligible positive triplets  ·  input yield",
                  "Rows remaining after each exclusion. Right column shows remaining / input.",
                  stats["positive_triplets"], total, 4.7)
    rows = [("User input", total, ratio(total, total))]
    rows.extend((STEPS[step["step"]], step["remaining"], ratio(step["remaining"], total))
                for step in stats["steps"])
    _rows(fig, rows, total)
    return fig


def _split_summary(stats: dict) -> Figure:
    total = stats["total_positives"]
    fig = Figure(figsize=(9, 4))
    fig.text(.03, .91, "Positive triplets by split", fontsize=14, weight="bold")
    fig.text(.03, .84, "Bars show positive shares. Vertical marks show targets.",
             color=MUTED)
    fig.text(.84, .84, "Actual / total", ha="right", color=MUTED)
    fig.text(.974, .84, "Target", ha="right", color=MUTED)
    ax = fig.add_axes([.17, .48, .43, .32])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(2.5, -.5)
    columns = [("Positives", "positives"), ("Presumed neg.", "presumed_negatives"),
               ("Rows", "rows"), ("CDR3β", "distinct_cdr3b"), ("Epitopes", "distinct_epitopes"),
               ("HLA", "distinct_hla")]
    fig.text(.03, .39, "Exported rows", weight="bold")
    fig.text(.62, .39, "Distinct values across both labels", weight="bold")
    for j, (title, _) in enumerate(columns):
        fig.text(.28 + .137 * j, .31, title, ha="right", color=MUTED)
    for i, (name, split) in enumerate(stats["splits"].items()):
        target = split["target_share"]
        ax.barh(i, 1, height=.48, color=GRID)
        ax.barh(i, split["positive_share"] or 0, height=.48, color=TEAL)
        ax.vlines(target, i - .34, i + .34, color=INK, linewidth=2)
        ax.text(-.32, i, SPLIT_LABELS[name], va="center")
        ax.text(1.56, i, ratio(split["positives"], total), va="center", ha="right")
        ax.text(1.87, i, f"{target:.2%}", va="center", ha="right", color=MUTED)
        y = .23 - .085 * i
        fig.text(.03, y, SPLIT_LABELS[name])
        for j, (_, key) in enumerate(columns):
            fig.text(.28 + .137 * j, y, f"{split[key]:,}", ha="right")
    return fig


def _abundance(stats: dict) -> Figure:
    fig = Figure(figsize=(9, 4.9))
    fig.text(.03, .93, "Epitope abundance across HLA alleles", fontsize=14, weight="bold")
    maximum = max((int(k) for group in stats.values() for k in group["distribution"]), default=1)
    # A common x scale keeps the panels comparable even with a long tail.
    log_scale = maximum > 20
    fig.text(.03, .87, "Share of distinct epitopes at each observed number of positive triplets.",
             color=MUTED)
    for i, (name, group) in enumerate(stats.items()):
        left = .085 + .32 * i
        fig.text(left + .11, .77, SPLIT_LABELS[name], ha="center", weight="bold")
        ax = fig.add_axes([left, .41, .22, .30])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID)
        ax.set_yticks([0, .5, 1], ["0%", "50%", "100%"])
        ax.set_ylim(0, 1.08)
        if log_scale:
            ax.set_xscale("log")
            ax.set_xlim(.8, maximum * 1.25)
            ticks = [10**j for j in range(len(str(maximum)))]
            ax.set_xticks(ticks, [str(k) if k < 1000 else f"{k // 1000}k" for k in ticks],
                           fontsize=9)
            ax.minorticks_off()
        else:
            ax.set_xlim(.5, maximum + .5)
            ax.set_xticks(range(1, maximum + 1, (maximum + 4) // 5))
        total = group["distinct_epitopes"]
        if total:
            x = [int(k) for k in group["distribution"]]
            y = [n / total for n in group["distribution"].values()]
            ax.vlines(x, 0, y, color=BLUE, linewidth=2)
            ax.scatter(x, y, s=22, color=TEAL, clip_on=False, zorder=3)
        else:
            ax.text(.5, .5, EMPTY, transform=ax.transAxes, ha="center")
    xlabel = "Positive triplets per epitope" + (" (log scale)" if log_scale else "")
    fig.text(.51, .30, xlabel, ha="center", color=MUTED)
    for j, (title, key) in enumerate([("Top 1", "top_1"), ("Top 10", "top_10"),
                                      ("Singletons", "singletons")]):
        y = .21 - .08 * j
        fig.text(.025, y, title, color=MUTED, fontsize=9)
        for i, group in enumerate(stats.values()):
            metric = group[key]
            fig.text(.32 + .32 * i, y, ratio(metric["count"], metric["denominator"]),
                     ha="right", fontsize=9)
    return fig


def _sequence_figure(title, caption, references, width, body_height):
    labels = SPLIT_LABELS.copy()
    legend = []
    for i, (key, file) in enumerate(references.items(), 1):
        labels[key] = f"Ref {i}"
        legend.extend(wrap(f"Ref {i} · {file['filename']}", width=80))
    height = body_height + .23 * len(legend) + .15
    fig = Figure(figsize=(width, height))
    fig.text(.03, 1 - .32 / height, title, weight="bold", fontsize=14)
    fig.text(.03, 1 - .58 / height, caption, color=MUTED)
    for i, line in enumerate(legend):
        fig.text(.03, 1 - (body_height + .23 * (i + 1)) / height, line,
                 color=MUTED, fontsize=9, parse_math=False)
    return fig, labels


def _cell(ax, x, y, value, text, key):
    ax.add_patch(Rectangle((x - .5, y - .5), 1, 1, facecolor=HEAT(float(value)),
                           edgecolor="white", linewidth=1.5))
    ax.text(x, y, text, ha="center", va="center", fontsize=9,
            color="white" if value > .75 else INK, gid=key)


def _sequence_overlap(stats: dict) -> Figure:
    size = len(stats["cdr3b"]["intersection"])
    width = max(9, 2.3 + 1.34 * size)
    fig, labels = _sequence_figure(
        "Shared sequences", "Distinct matches. Diagonals show set sizes. Shading uses a log scale per panel.",
        stats["references"], width, 1.5 + .44 * size)
    height = fig.get_figheight()
    for i, (field, title) in enumerate(FIELDS.items()):
        matrix = stats[field]["intersection"]
        peak = max(matrix[k][k] for k in matrix) or 1
        left = i * .5 + .93 / width
        ax = fig.add_axes([left, 1 - (1.36 + .44 * size) / height,
                           .5 - 1.12 / width, .44 * size / height])
        ax.set_xlim(-.5, size - .5)
        ax.set_ylim(size - .5, -.5)
        ax.set_xticks(range(size), labels.values(), fontsize=9)
        ax.xaxis.tick_top()
        ax.set_yticks(range(size), labels.values(), fontsize=9)
        ax.set_title(title, weight="bold", pad=10, color=INK)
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
    width = max(9, 2.75 + .7 * max(map(len, bins.values())))
    rows = 2 * (1 + len(references))
    panel = .76 + .49 * rows
    fig, labels = _sequence_figure(
        "Nearest Levenshtein distance",
        "Each cell shows the count and share of distinct queries at that minimum edit distance.",
        references, width, .75 + 2 * panel)
    height = fig.get_figheight()
    for i, (field, title) in enumerate(FIELDS.items()):
        top = .75 + i * panel
        fig.text(.03, 1 - (top + .15) / height, title, weight="bold", fontsize=12)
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
                    ax.text(.5, y, EMPTY, ha="center", va="center", transform=ax.get_yaxis_transform())
                y += 1
    return fig


def _views(summary: dict) -> Iterator[tuple[str, Figure]]:
    yield "cdr3_length", _lengths(summary["cdr3_length"], receptor=True)
    yield "epitope_length", _lengths(summary["epitope_length"], receptor=False)
    yield "hla_distribution", _hla(summary["hla"])
    yield "cleaning_flow", _flow(summary["cleaning"])
    if summary["mode"] == "build":
        yield "split_summary", _split_summary(summary["split_summary"])
        yield "epitope_abundance", _abundance(summary["epitope_abundance"])
        yield "sequence_overlap", _sequence_overlap(summary["sequence_overlap"])
        yield "nearest_distance", _nearest_distance(summary["nearest_distance"],
                                                    summary["sequence_overlap"]["references"])


def draw_figures(summary: dict) -> Iterator[tuple[str, bytes]]:
    """Render selectable text without pyplot, a display server or a global backend switch."""
    with rc_context({"svg.fonttype": "none", "svg.hashsalt": "tcrkit", "font.size": 10,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.linewidth": 0, "xtick.major.size": 0,
                     "ytick.major.size": 0, "text.usetex": False}):
        for name, fig in _views(summary):
            stream = BytesIO()
            fig.savefig(stream, format="svg", metadata={"Date": None})
            yield name, stream.getvalue()
