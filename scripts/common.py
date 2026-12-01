"""Helpers shared by the tools in this folder.

Import this module before numpy: it keeps the numerical libraries single
threaded when no thread count is set, which the Mercury login node needs (few
processes per user). The tools read output files only. They work on runs of
this code and on runs of the earlier TensorFlow code, whose output folders have
the same simulation files.
"""
import os
import pathlib
import sys

for thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(thread_variable, "1")
# The tools import code from scripts/ and solver/: leave no cache files there.
sys.dont_write_bytecode = True

# Folder that holds solver/ and scripts/: the repository, or the code copy of a run.
CODE_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from solver.params import parameter_file, read_run_parameters  # noqa: E402
from solver.regimes import SOLVE_ORDER  # noqa: E402

# The six HJB regimes, each listed after the regimes whose value networks it loads.
REGIMES_IN_SOLVE_ORDER = SOLVE_ORDER


def trained_logK_max(export_folder):
    """Return the upper end of the log K range on which the networks of one run were trained.

    A run of this code records its parameters in <export folder>/run_parameters.txt. A run
    of the TensorFlow code recorded them in <Regime>/params.txt of every regime. The script
    stops if the regimes of such a run disagree or if no record is found.

    Parameters
    ----------
    export_folder : pathlib.Path
        Output folder of one run, with the regime subfolders.

    Returns
    -------
    float
        logK_max of the run.
    """
    if parameter_file(export_folder.parent).exists():
        # A record written before a parameter was added to the code is still read.
        return read_run_parameters(export_folder.parent, complete=False).logK_max
    recorded = {}
    for regime in REGIMES_IN_SOLVE_ORDER:
        regime_record = export_folder / regime / "params.txt"
        if not regime_record.exists():
            continue
        with open(regime_record) as handle:
            values = [float(line.split(":", 1)[1]) for line in handle if line.startswith("logK_max:")]
        if values:
            # A rerun into the same folder appends a new block: the last one is the current run.
            recorded[regime] = values[-1]
    if not recorded:
        sys.exit(f"{export_folder}: no run_parameters.txt and no <Regime>/params.txt records logK_max")
    if len(set(recorded.values())) > 1:
        sys.exit(f"{export_folder}: regimes were trained on different log K ranges: {recorded}")
    return next(iter(recorded.values()))


def parse_labelled_folders(arguments):
    """Turn command line arguments LABEL=EXPORT_FOLDER into a dictionary.

    An export folder is the folder that holds the six regime subfolders of one
    run (RUN_FOLDER/output for runs submitted with submit_run.sh).

    Parameters
    ----------
    arguments : list of str
        Arguments of the form LABEL=EXPORT_FOLDER.

    Returns
    -------
    dict
        Label -> pathlib.Path of the export folder, in the order given.
    """
    folders = {}
    for argument in arguments:
        label, separator, folder = argument.partition("=")
        if not separator or not label or not pathlib.Path(folder).is_dir():
            sys.exit(f"expected LABEL=EXPORT_FOLDER with an existing folder, got: {argument}")
        if label in folders:
            sys.exit(f"label used twice: {label}")
        folders[label] = pathlib.Path(folder).resolve()
    return folders


def simulation_folders(export_folder):
    """List the deterministic simulation outputs of one export folder.

    Parameters
    ----------
    export_folder : pathlib.Path
        Folder that holds SimulationDeterministic/.

    Returns
    -------
    dict
        xi label as in the folder name (for example "0.100") -> folder with
        one text file per simulated series, sorted by xi.
    """
    base = export_folder / "SimulationDeterministic"
    folders = sorted(base.glob("SimulationOutputs_ξ_*"), key=lambda folder: float(folder.name.split("_")[-1]))
    return {folder.name.split("_")[-1]: folder for folder in folders}
