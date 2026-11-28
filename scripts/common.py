"""Helpers shared by the analysis scripts in this folder.

Import this module before numpy or tensorflow: it keeps the numerical
libraries single threaded when no thread count is set, which the Mercury
login node needs (few processes per user).
"""
import os
import pathlib
import sys

for thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                        "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ.setdefault(thread_variable, "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# The tools import code from scripts/ and models/: leave no cache files there.
sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS_FOLDER = REPO_ROOT / "models"
sys.path.insert(0, str(MODELS_FOLDER))

from params import PARAMS  # noqa: E402

# The six HJB regimes, each listed after the regimes whose value networks it loads.
REGIMES_IN_SOLVE_ORDER = (
    "PostDamagePostTech", "PostDamageIntermTech", "PreDamagePostTech",
    "PostDamagePreTech", "PreDamageIntermTech", "PreDamagePreTech",
)
# Regimes whose trained value networks each regime loads as continuation values.
UPSTREAM_REGIMES = {
    "PostDamagePostTech": (),
    "PostDamageIntermTech": ("PostDamagePostTech",),
    "PreDamagePostTech": ("PostDamagePostTech",),
    "PostDamagePreTech": ("PostDamagePostTech", "PostDamageIntermTech"),
    "PreDamageIntermTech": ("PreDamagePostTech", "PostDamageIntermTech"),
    "PreDamagePreTech": ("PreDamagePostTech", "PreDamageIntermTech", "PostDamagePreTech"),
}


def trained_logK_max(export_folder):
    """Return the upper end of the log K range on which the networks of one run were trained.

    Every regime script appends its parameters to <Regime>/params.txt. The
    value is read from there, so runs trained on different ranges can be
    compared. The script stops if the regimes of the run disagree or if no
    regime records the value.

    Parameters
    ----------
    export_folder : pathlib.Path
        Folder with the regime subfolders of one run.

    Returns
    -------
    float
        logK_max of the run.
    """
    recorded = {}
    for regime in REGIMES_IN_SOLVE_ORDER:
        parameter_file = export_folder / regime / "params.txt"
        if not parameter_file.exists():
            continue
        with open(parameter_file) as handle:
            values = [float(line.split(":", 1)[1]) for line in handle if line.startswith("logK_max:")]
        if values:
            # A rerun into the same folder appends a new block: the last one is the current run.
            recorded[regime] = values[-1]
    if not recorded:
        sys.exit(f"{export_folder}: no <Regime>/params.txt records logK_max")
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
        ξ label as in the folder name (for example "0.100") -> folder with
        one text file per simulated series, sorted by ξ.
    """
    base = export_folder / "SimulationDeterministic"
    folders = sorted(base.glob("SimulationOutputs_ξ_*"), key=lambda folder: float(folder.name.split("_")[-1]))
    return {folder.name.split("_")[-1]: folder for folder in folders}
