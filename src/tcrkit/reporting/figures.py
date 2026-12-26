"""Headless SVG views of the aggregate input counts."""
from collections.abc import Iterator
from io import BytesIO

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

INK = "#19354a"
MUTED = "#526b80"
TEAL = "#08786f"
BLUE = "#6585af"
GRID = "#e6edf1"
EMPTY = "No available data"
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


def draw_inputs(summary: dict) -> Iterator[tuple[str, bytes]]:
    """Render selectable text without pyplot, a display server or a global backend switch."""
    with rc_context({"svg.fonttype": "none", "svg.hashsalt": "tcrkit", "font.size": 10,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.linewidth": 0, "xtick.major.size": 0,
                     "ytick.major.size": 0, "text.usetex": False}):
        for name, fig in (
            ("cdr3_length", _lengths(summary["cdr3_length"], receptor=True)),
            ("epitope_length", _lengths(summary["epitope_length"], receptor=False)),
            ("hla_distribution", _hla(summary["hla"])),
            ("cleaning_flow", _flow(summary["cleaning"])),
        ):
            stream = BytesIO()
            fig.savefig(stream, format="svg", metadata={"Date": None})
            yield name, stream.getvalue()
