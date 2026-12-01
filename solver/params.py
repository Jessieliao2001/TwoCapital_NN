"""The one place where the parameters of a run are read.

A run takes every parameter from the parameter block at the top of
scripts/submit_run.sh. At submission the block is written to
<run folder>/output/run_parameters.txt, one line "name=value" per parameter,
and the training, the simulation and the tools read that file through this
module. This module holds names and kinds only. It holds no value and no
default: a missing parameter is an error.

The parameter names are the paper's symbols spelled in English (delta,
Gamma_d, lambda_3, ...). The comments of the parameter block give the symbol
next to each name.

Standard library only, so the submit script can call it on the login node.

Command line:
    python -m solver.params check RUN_FOLDER
    python -m solver.params value RUN_FOLDER NAME
"""
import pathlib
import sys

# Kind of every parameter a run needs: "number" (a decimal number or a fraction
# of two integers such as 1/3), "integer", "numbers" (numbers separated by commas),
# "names" (words separated by commas), "switch" (yes or no) and "text".
REQUIRED_NAMES = {
    # Initial state of the simulation.
    "K0": "number", "Z0": "number", "Y0": "number", "R0": "number",
    # Sampling ranges of the six state columns.
    "logK_min": "number", "logK_max": "number", "Z_min": "number", "Z_max": "number",
    "Y_min": "number", "Y_max": "number", "logR_min": "number", "logR_max": "number",
    "lambda_3_min": "number", "lambda_3_max": "number", "log_xi_min": "number", "log_xi_max": "number",
    # Technology and technology jumps.
    "A_d": "number", "A_g": "number", "A_g_prime": "number", "A_g_prime_prime": "number",
    "pi": "number", "varrho": "number", "tech_jump_intensity_scale": "number",
    # Preferences, capital and R&D.
    "delta": "number",
    "alpha_d": "number", "Gamma_d": "number", "theta_d": "number", "sigma_d": "number",
    "alpha_g": "number", "Gamma_g": "number", "theta_g": "number", "sigma_g": "number",
    "zeta": "number", "psi_0": "number", "psi_1": "number", "sigma_r": "number",
    # Climate and damages.
    "theta_bar": "number", "eta": "number", "varsigma": "number",
    "lambda_1": "number", "lambda_2": "number", "L": "integer", "lambda_3_values": "numbers",
    "r_1": "number", "r_2": "number", "y_lower": "number", "y_upper": "number",
    # Networks.
    "num_hidden_layers": "integer", "num_neurons": "integer",
    "hidden_activations": "names", "output_activations": "names", "batch_norm_epsilon": "number",
    # Training.
    "seed": "integer", "batch_size": "integer", "num_iterations": "integer", "logging_frequency": "integer",
    "value_learning_rate": "number", "control_learning_rate": "number",
    "control_learning_rate_post_tech": "number", "warmup_fraction": "number",
    "gradient_clip_norm": "number", "adam_beta_1": "number", "adam_beta_2": "number", "adam_epsilon": "number",
    "log_argument_floor": "number", "penalty_offset": "number",
    "validation_batch_size": "integer", "validation_batches": "integer", "validation_control_weight": "number",
    "checkpoint_frequency": "integer", "pretrained_folder": "text",
    # Simulation.
    "simulation_xis": "numbers", "simulation_T": "number", "simulation_dt": "number",
    "simulation_Z_margin": "number",
    # Slurm, folders and execution, recorded with the rest. cpus_per_task is also the number of threads.
    "runs_root": "text", "time_limit": "text", "cpus_per_task": "integer", "compile_training": "switch",
    "compile_tolerance": "number",
}


def _number(text):
    """Convert "0.01", "4e-5" or a fraction of two integers such as "1/3" to a float."""
    numerator, slash, denominator = text.partition("/")
    if slash:
        return int(numerator) / int(denominator)
    return float(text)


def _convert(kind, text):
    """Convert the text of one value to its kind. Raises ValueError if it does not fit."""
    if kind == "number":
        return _number(text)
    if kind == "integer":
        return int(text)
    if kind == "switch":
        if text not in ("yes", "no"):
            raise ValueError("neither yes nor no")
        return text == "yes"
    items = [item.strip() for item in text.split(",")]
    if kind == "numbers":
        return tuple(_number(item) for item in items)
    if kind == "names":
        if not all(items):
            raise ValueError("empty name")
        return tuple(items)
    if not text:
        raise ValueError("empty text")
    return text


class Params:
    """One set of run parameters, read only. Values are attributes, for example p.delta and p.batch_size."""

    def __init__(self, values):
        """Store the values. Use parse_parameters or read_run_parameters to build one from text."""
        object.__setattr__(self, "_values", dict(values))

    def __getattr__(self, name):
        """Return the value of one parameter."""
        # Internal names are never parameters. Without this line a copy of the object, which looks
        # up such names before _values exists, would call this method without end.
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._values[name]
        except KeyError:
            raise AttributeError(f"no parameter named {name}") from None

    def __setattr__(self, name, value):
        """Parameters cannot be changed after they are read."""
        raise AttributeError("run parameters are read only")

    def as_dict(self):
        """Return a copy of all values as a dictionary name -> value."""
        return dict(self._values)


def parse_parameters(text, source="parameters", complete=True):
    """Read parameters from lines "name=value" and check them.

    Parameters
    ----------
    text : str
        One parameter per line. Everything after "#" is a comment. Empty lines are skipped.
    source : str
        Name of the text in error messages.
    complete : bool
        True for a program that runs with the parameters: every name of REQUIRED_NAMES must
        be there. False for a tool that only looks up values in the record of a finished
        run, which may have been written before a parameter was added: names that are
        missing are then simply absent from the result.

    Returns
    -------
    Params

    Raises
    ------
    ValueError
        Listing every problem: a line that is not "name=value", a name given twice, a missing
        name, an unknown name, a value that does not fit its kind, or an inconsistent value.
    """
    raw, problems = {}, []
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name, separator, value = line.partition("=")
        name, value = name.strip(), value.strip()
        if not separator or not name:
            problems.append(f"line {number} is not name=value: {line}")
        elif name in raw:
            problems.append(f"{name} is given twice")
        else:
            raw[name] = value
    if complete:
        problems += [f"{name} is missing" for name in REQUIRED_NAMES if name not in raw]
    problems += [f"{name} is not a parameter of the code" for name in raw if name not in REQUIRED_NAMES]

    values = {}
    for name, kind in REQUIRED_NAMES.items():
        if name in raw:
            try:
                values[name] = _convert(kind, raw[name])
            except (ValueError, ZeroDivisionError):
                problems.append(f"{name}={raw[name]} is not of kind {kind}")
    if not problems and complete:
        problems += _inconsistencies(values)
    if problems:
        raise ValueError(f"{source}:\n  " + "\n  ".join(problems))
    return Params(values)


def _inconsistencies(values):
    """Return the problems of a complete set of values that a kind check cannot see."""
    problems = []
    if values["theta_d"] <= 0 or values["theta_g"] <= 0:
        problems.append("theta_d and theta_g must be positive")
    if not 0 <= values["pi"] <= 1:
        problems.append("pi must lie in [0, 1]")
    if len(values["lambda_3_values"]) != values["L"]:
        problems.append("lambda_3_values must have L entries")
    for name in ("hidden_activations", "output_activations"):
        if len(values[name]) != 4:
            problems.append(f"{name} needs four names: value network, i_g, i_d, i_r")
    for name in ("L", "num_hidden_layers", "num_neurons", "batch_size", "num_iterations", "logging_frequency",
                 "validation_batch_size", "validation_batches", "checkpoint_frequency", "cpus_per_task"):
        if values[name] <= 0:
            problems.append(f"{name} must be positive")
    for low, high in (("logK_min", "logK_max"), ("Z_min", "Z_max"), ("Y_min", "Y_max"), ("logR_min", "logR_max"),
                      ("lambda_3_min", "lambda_3_max"), ("log_xi_min", "log_xi_max")):
        if not values[low] < values[high]:
            problems.append(f"{low} must be below {high}")
    return problems


def parameter_file(run_folder):
    """Return the path of the parameter record of a run, <run folder>/output/run_parameters.txt."""
    return pathlib.Path(run_folder) / "output" / "run_parameters.txt"


def read_run_parameters(run_folder, complete=True):
    """Read and check the parameters of one run.

    Parameters
    ----------
    run_folder : str or pathlib.Path
        Folder of the run. Its file output/run_parameters.txt was written at submission.
    complete : bool
        See parse_parameters.

    Returns
    -------
    Params
    """
    path = parameter_file(run_folder)
    return parse_parameters(path.read_text(), source=str(path), complete=complete)


if __name__ == "__main__":
    usage = "usage: python -m solver.params check RUN_FOLDER | value RUN_FOLDER NAME"
    if len(sys.argv) < 3 or (sys.argv[1], len(sys.argv)) not in (("check", 3), ("value", 4)):
        sys.exit(usage)
    try:
        parameters = read_run_parameters(sys.argv[2])
    except (OSError, ValueError) as error:
        sys.exit(f"parameter check failed. {error}")
    if sys.argv[1] == "check":
        print(f"{len(parameters.as_dict())} parameters read from {parameter_file(sys.argv[2])}")
    elif sys.argv[3] in REQUIRED_NAMES:
        # The value as the programs read it, so that the submit script needs no parser of its own.
        print(getattr(parameters, sys.argv[3]))
    else:
        sys.exit(f"{sys.argv[3]} is not a parameter of the code")
