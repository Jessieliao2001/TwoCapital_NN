"""Compare two sets of deterministic simulation outputs series by series.

Usage: python scripts/compare_simulation_outputs.py FOLDER_OURS FOLDER_REFERENCE

Both folders are SimulationDeterministic folders that contain one subfolder
SimulationOutputs_ξ_<xi> per value of xi, each with one text file per series
(E.txt, RD.txt, I_d.txt and so on). For every series of the reference the
script prints the largest absolute difference and that difference relative to
the largest absolute value of the reference series. Series that are missing,
not numeric, of a different length or not finite get a note. The exit status
is 1 if any series has an unexpected note, 2 if a folder is missing.
"""
import pathlib
import sys

import common  # noqa: F401  (keeps the numerical libraries single threaded on the login node)

import numpy as np  # noqa: E402

# Notes that are expected in a faithful reproduction: the accounting file is
# text, and λ3 is zero along the whole deterministic path (no relative size).
EXPECTED_NOTES = {
    ("first_jump_density_accounting", "not numeric in reference"),
    ("λ3", "reference all zero"),
}


def load_series(path):
    """Read one text series; return None if it is not purely numeric."""
    try:
        return np.atleast_1d(np.loadtxt(path))
    except ValueError:
        return None


def compare_series(reference_file, ours_file):
    """Compare one series file of the reference with ours.

    Returns
    -------
    tuple
        (shape of ours, largest absolute difference, relative difference, note).
    """
    if not ours_file.exists():
        return "-", np.nan, np.nan, "missing in ours"
    reference, ours = load_series(reference_file), load_series(ours_file)
    if reference is None or ours is None:
        return "-", np.nan, np.nan, "not numeric in " + ("reference" if reference is None else "ours")
    if reference.shape != ours.shape:
        return str(ours.shape), np.nan, np.nan, f"shape differs from reference {reference.shape}"
    if not (np.all(np.isfinite(ours)) and np.all(np.isfinite(reference))):
        return str(ours.shape), np.nan, np.nan, "non finite values"
    difference = float(np.max(np.abs(ours - reference)))
    scale = float(np.max(np.abs(reference)))
    if scale == 0:
        return str(ours.shape), difference, np.nan, "reference all zero"
    return str(ours.shape), difference, difference / scale, ""


def compare_folders(folder_ours, folder_reference):
    """Return rows (xi folder, series, shape, max abs diff, relative diff, note)."""
    rows = []
    for reference_xi in sorted(folder_reference.glob("SimulationOutputs_*")):
        ours_xi = folder_ours / reference_xi.name
        if not ours_xi.is_dir():
            rows.append((reference_xi.name, "-", "-", np.nan, np.nan, "folder missing in ours"))
            continue
        for reference_file in sorted(reference_xi.glob("*.txt")):
            result = compare_series(reference_file, ours_xi / reference_file.name)
            rows.append((reference_xi.name, reference_file.stem) + result)
    return rows


def main():
    """Print the comparison table: per xi, series with a note first, then by decreasing relative difference."""
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    folder_ours, folder_reference = (pathlib.Path(argument) for argument in sys.argv[1:3])
    for folder in (folder_ours, folder_reference):
        if not folder.is_dir() or not list(folder.glob("SimulationOutputs_*")):
            print(f"no SimulationOutputs_* folders in {folder}", file=sys.stderr)
            sys.exit(2)

    rows = compare_folders(folder_ours, folder_reference)
    print(f"ours:      {folder_ours}\nreference: {folder_reference}")
    print(f"{'xi folder':28s} {'series':42s} {'max abs diff':>13s} {'relative':>10s}  note")
    for xi_name in sorted({row[0] for row in rows}):
        selected = [row for row in rows if row[0] == xi_name]
        selected.sort(key=lambda row: -(row[4] if np.isfinite(row[4]) else np.inf))
        for row in selected:
            print(f"{row[0]:28s} {row[1]:42s} {row[3]:13.3e} {row[4]:10.2e}  {row[5]}")

    compared = [row[4] for row in rows if not row[5]]
    flagged = [row for row in rows if row[5] and (row[1], row[5]) not in EXPECTED_NOTES]
    print(f"{len(rows)} series in the reference, {len(compared)} compared numerically, "
          f"{len(rows) - len(compared) - len(flagged)} with an expected note, {len(flagged)} with an unexpected note")
    if compared:
        print(f"largest relative difference {max(compared):.2e}, median {float(np.median(compared)):.2e}")
    for row in flagged:
        print(f"UNEXPECTED: {row[0]} {row[1]}: {row[5]}")
    sys.exit(1 if flagged else 0)


if __name__ == "__main__":
    main()
