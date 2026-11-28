"""Tabulate training losses and simulated paths of several runs side by side.

Usage: python scripts/summarize_runs.py LABEL=EXPORT_FOLDER [LABEL=EXPORT_FOLDER ...]

An export folder holds the six regime subfolders of one run and, after the
deterministic simulation, SimulationDeterministic/. The script prints three
tables in markdown: the losses at the last logged step (the saved networks
are those of the best step, not of the last one, their residuals are in the
output of evaluate_weights.py), the simulated series at selected years, and
the first year at which log K leaves the box the networks were trained on.
Nothing is written to disk, redirect the output to keep it.
"""
import csv
import sys

from common import REGIMES_IN_SOLVE_ORDER, parse_labelled_folders, simulation_folders, trained_logK_max

import numpy as np  # noqa: E402

LOSS_COLUMNS = ("loss_v", "loss_FOC_d", "loss_FOC_g", "loss_FOC_r", "loss_dv_dY")
# Series of the deterministic simulation shown in the path table, file name and label.
PATH_SERIES = (
    ("RD", "R&D over output"),
    ("E", "emissions E"),
    ("GreenInvestment", "green investment over output"),
    ("DirtyInvestment", "dirty investment over output"),
    ("ConsumptionOutputRatio", "consumption over output"),
    ("Z", "green capital share Z"),
    ("Y", "temperature Y"),
    ("logK", "log K"),
    ("logR", "log R"),
    ("tech_jump_prob", "distorted prob. that the first jump came by year t and is technology"),
    ("dmg_jump_prob", "distorted prob. that the first jump came by year t and is damage"),
)
YEARS_SHOWN = (0.0, 10.0, 30.0, 60.0)


def read_last_losses(history_file):
    """Return the last logged step and its losses from one training_history.csv.

    Returns
    -------
    tuple
        (step, dict loss name -> value), or None if the file does not exist or has no rows.
    """
    if not history_file.exists():
        return None
    with open(history_file, newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return None
    last_row = rows[-1]
    return int(last_row["step"]), {name: float(last_row[name]) for name in LOSS_COLUMNS if name in last_row}


def print_loss_table(runs):
    """Print one markdown row per run and regime with the losses of the last logged step.

    Parameters
    ----------
    runs : dict
        Label -> export folder of each run.
    """
    print("### Losses at the last logged step\n")
    print("The saved networks are those of the best step, not of the last one. "
          "For the residuals of the saved networks see the output of evaluate_weights.py. "
          "Each run measures its losses on its own training range, and the same networks have a larger "
          "residual on a wider range of log K, so compare runs with different ranges with evaluate_weights.py.\n")
    print("| run | upper end of log K | regime | step | " + " | ".join(LOSS_COLUMNS) + " |")
    print("|---|---|---|---|" + "---|" * len(LOSS_COLUMNS))
    for label, export_folder in runs.items():
        upper_bound = trained_logK_max(export_folder)
        for regime in REGIMES_IN_SOLVE_ORDER:
            result = read_last_losses(export_folder / regime / "training_history.csv")
            if result is None:
                continue
            step, losses = result
            cells = " | ".join(f"{losses[name]:.2e}" if name in losses else "" for name in LOSS_COLUMNS)
            print(f"| {label} | {upper_bound:g} | {regime} | {step} | {cells} |")
    print()


def print_path_table(runs):
    """Print each selected series at the years in YEARS_SHOWN, per run and xi.

    Parameters
    ----------
    runs : dict
        Label -> export folder of each run.
    """
    print("### Simulated paths at selected years\n")
    for file_name, series_label in PATH_SERIES:
        print(f"**{series_label}** (`{file_name}.txt`)\n")
        print("| run | ξ | " + " | ".join(f"year {year:g}" for year in YEARS_SHOWN) + " |")
        print("|---|---|" + "---|" * len(YEARS_SHOWN))
        for label, export_folder in runs.items():
            for xi_label, folder in simulation_folders(export_folder).items():
                series_file = folder / f"{file_name}.txt"
                if not series_file.exists():
                    continue
                time_grid = np.loadtxt(folder / "t.txt")
                series = np.loadtxt(series_file)
                # Nearest grid point to each requested year (the grid is monthly).
                values = [series[int(np.argmin(np.abs(time_grid - year)))] for year in YEARS_SHOWN]
                print(f"| {label} | {xi_label} | " + " | ".join(f"{value:.4g}" for value in values) + " |")
        print()


def print_bound_table(runs):
    """Print the first year at which the simulated log K exceeds the range the run was trained on.

    Parameters
    ----------
    runs : dict
        Label -> export folder of each run.
    """
    print("### First year outside the training box\n")
    print("| run | ξ | upper end of log K in training | first year above | log K at the last year |")
    print("|---|---|---|---|---|")
    for label, export_folder in runs.items():
        # Each run is checked against its own training range.
        upper_bound = trained_logK_max(export_folder)
        for xi_label, folder in simulation_folders(export_folder).items():
            time_grid = np.loadtxt(folder / "t.txt")
            logK_path = np.loadtxt(folder / "logK.txt")
            above = np.nonzero(logK_path > upper_bound)[0]
            first_year = f"{time_grid[above[0]]:.1f}" if above.size else "never"
            print(f"| {label} | {xi_label} | {upper_bound:g} | {first_year} | {logK_path[-1]:.3f} |")
    print()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    labelled_runs = parse_labelled_folders(sys.argv[1:])
    print_loss_table(labelled_runs)
    print_path_table(labelled_runs)
    print_bound_table(labelled_runs)
