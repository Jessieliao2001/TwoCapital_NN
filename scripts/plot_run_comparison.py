"""Plot the deterministic simulation paths of several runs in one figure.

Usage: python scripts/plot_run_comparison.py XI OUTPUT_FILE LABEL=EXPORT_FOLDER[@SLOT[/STYLE]] [...]

XI is the folder suffix of the simulation outputs (for example 0.100). Each
export folder holds SimulationDeterministic/ of one run, the label is shown in
the legend. At most six runs. The figure has one panel per series, all panels
share the time axis.

Without a suffix the runs take the colours in fixed order and one line style
each. With more than three runs, give the suffix so that colour and line style
each carry one attribute of the runs (for example colour for the equations and
the training range, line style for the learning rate): SLOT is the colour,
1 to 6 in the fixed order, or 0 for the neutral colour of a reference run.
STYLE is solid, dashed, dashdot or dotted (default solid).
"""
import sys

from common import parse_labelled_folders, simulation_folders, trained_logK_max

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Panels: file name, panel title, factor applied to the series.
PANELS = (
    ("RD", "R&D investment, percent of output", 100.0),
    ("E", "Emissions", 1.0),
    ("Z", "Green share of capital", 1.0),
    ("DirtyInvestment", "Dirty investment, percent of output", 100.0),
    ("ConsumptionOutputRatio", "Consumption, percent of output", 100.0),
    ("logK", "log K (dotted: upper end of a training range)", 1.0),
)
# Categorical colours in fixed order (blue, orange, aqua, yellow, magenta, green). Only the
# first three stay apart for every pair of lines, so with more runs reuse a colour and vary
# the line style (see the module docstring).
SERIES_COLOURS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")
# Colour of a reference run (slot 0), a neutral that is not one of the categorical colours.
REFERENCE_COLOUR = "#52514e"
LINE_STYLES = {"solid": "-", "dashed": "--", "dashdot": "-.", "dotted": ":"}
# Line styles of runs given without a suffix, in order.
DEFAULT_LINE_STYLES = ("solid", "dashed", "dashdot", "dotted", "solid", "dashed")
MAXIMUM_RUNS = len(SERIES_COLOURS)
LEGEND_COLUMNS = 3
TEXT_COLOUR, MUTED_COLOUR, GRID_COLOUR = "#1a1a19", "#6b6a63", "#e4e3dd"
# A training bound is drawn in the log K panel if it lies at most this far above the highest path.
BOUND_MARGIN = 0.5


def split_line_appearance(arguments):
    """Separate the optional @SLOT[/STYLE] suffix from each run argument.

    Parameters
    ----------
    arguments : list of str
        Arguments of the form LABEL=EXPORT_FOLDER or LABEL=EXPORT_FOLDER@SLOT[/STYLE].

    Returns
    -------
    plain_arguments : list of str
        The arguments without the suffix, for parse_labelled_folders.
    appearances : list of tuple
        (colour, matplotlib line style) of each run, in the order given.
    """
    plain_arguments, appearances = [], []
    for position, argument in enumerate(arguments):
        plain_argument, separator, suffix = argument.rpartition("@")
        if not separator:
            # No suffix: colour and line style by position.
            plain_arguments.append(argument)
            appearances.append((SERIES_COLOURS[position], LINE_STYLES[DEFAULT_LINE_STYLES[position]]))
            continue
        slot_text, _, style_name = suffix.partition("/")
        style_name = style_name or "solid"
        if not slot_text.isdigit() or int(slot_text) > len(SERIES_COLOURS) or style_name not in LINE_STYLES:
            sys.exit(f"expected @SLOT[/STYLE] with SLOT 0 to {len(SERIES_COLOURS)} and STYLE one of "
                     f"{', '.join(LINE_STYLES)}, got: {argument}")
        slot = int(slot_text)
        colour = REFERENCE_COLOUR if slot == 0 else SERIES_COLOURS[slot - 1]
        plain_arguments.append(plain_argument)
        appearances.append((colour, LINE_STYLES[style_name]))
    if len(set(appearances)) < len(appearances):
        sys.exit("two runs have the same colour and line style")
    return plain_arguments, appearances


def plot_comparison(xi_label, output_file, runs, appearances):
    """Draw all panels for the given runs and save the figure.

    Parameters
    ----------
    xi_label : str
        Folder suffix of the simulation outputs, for example "0.100".
    output_file : str
        Path of the PNG file to write.
    runs : dict
        Legend label -> export folder of each run, at most six.
    appearances : list of tuple
        (colour, matplotlib line style) of each run, in the order of runs.
    """
    figure, axes = plt.subplots(2, 3, figsize=(13.5, 7.2), sharex=True)
    for axis, (file_name, title, factor) in zip(axes.ravel(), PANELS):
        for (label, export_folder), (colour, line_style) in zip(runs.items(), appearances):
            available = simulation_folders(export_folder)
            if xi_label not in available:
                sys.exit(f"{label}: no simulation for ξ label {xi_label}, available: {', '.join(available)}")
            folder = available[xi_label]
            axis.plot(np.loadtxt(folder / "t.txt"), factor * np.loadtxt(folder / f"{file_name}.txt"),
                      color=colour, linestyle=line_style, linewidth=2, label=label)
        if file_name == "logK":
            # Mark the upper end of each training range that the plotted paths reach or come
            # close to. A bound far above the paths is left out, it would only stretch the axis.
            highest_plotted = max(np.nanmax(line.get_ydata()) for line in axis.get_lines())
            for upper_bound in sorted({trained_logK_max(export_folder) for export_folder in runs.values()}):
                if upper_bound <= highest_plotted + BOUND_MARGIN:
                    axis.axhline(upper_bound, color=MUTED_COLOUR, linewidth=1, linestyle=":")
        axis.set_title(title, fontsize=11, color=TEXT_COLOUR, loc="left")
        axis.grid(True, color=GRID_COLOUR, linewidth=0.8)
        axis.tick_params(colors=MUTED_COLOUR, labelsize=9)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color(GRID_COLOUR)
    for axis in axes[-1]:
        axis.set_xlabel("Year", fontsize=10, color=MUTED_COLOUR)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    # Legend above the panels, in rows of at most LEGEND_COLUMNS entries.
    legend_rows = -(-len(runs) // LEGEND_COLUMNS)
    figure.legend(handles, labels, loc="upper center", ncol=min(len(runs), LEGEND_COLUMNS), frameon=False,
                  fontsize=11, handlelength=3.2)
    figure.tight_layout(rect=(0, 0, 1, 0.985 - 0.045 * legend_rows))
    figure.savefig(output_file, dpi=150, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    if len(sys.argv) < 4 or len(sys.argv) > 3 + MAXIMUM_RUNS:
        sys.exit(__doc__)
    run_arguments, line_appearances = split_line_appearance(sys.argv[3:])
    plot_comparison(sys.argv[1], sys.argv[2], parse_labelled_folders(run_arguments), line_appearances)
