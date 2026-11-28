"""Evaluate several sets of trained weights on one common sample, regime by regime.

Usage: python scripts/evaluate_weights.py [--regimes REGIME,REGIME] LABEL=EXPORT_FOLDER LABEL=EXPORT_FOLDER [...]

An export folder holds the regime subfolders of one run. The first one is the
reference. A regime is evaluated only if every export folder has trained
networks for it and for the regimes it loads. All weight sets are evaluated
with the model classes of this repository (models/) on the same sample of
states, so the numbers are comparable across runs:

1. residuals: root mean square of the HJB residual (rhs - δ v) and of the
   first order conditions (in the order FOC_d, FOC_g, FOC_r), as returned by
   objective_fn(training=False),
2. levels: mean of v and of the controls i_g, i_d, i_r over the sample, and
   their values at the initial state of the deterministic simulation,
3. distance to the reference: root mean square difference of v and of each
   control over the sample.

Weights trained under an earlier version of the equations are evaluated with
the current equations: their residual then measures the current HJB. The
model code is only imported, never modified. Output is markdown on stdout.
"""
import importlib
import math
import sys

from common import MODELS_FOLDER, REGIMES_IN_SOLVE_ORDER, UPSTREAM_REGIMES, parse_labelled_folders, trained_logK_max

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from params import PARAMS, investment_rate_activation  # noqa: E402

# Regimes with an R&D control (the technology has not reached A_g'' yet).
REGIMES_WITH_RD = ("PostDamageIntermTech", "PostDamagePreTech", "PreDamageIntermTech", "PreDamagePreTech")
# Network settings of the launch (scripts/launch_settings.sh).
HIDDEN_LAYER_ACTIVATIONS = {"v_nn": "swish", "i_g_nn": "tanh", "i_d_nn": "tanh", "i_r_nn": "softplus"}
OUTPUT_LAYER_ACTIVATIONS = {"v_nn": "softplus", "i_g_nn": "custom", "i_d_nn": "custom", "i_r_nn": "softplus"}
NUM_HIDDEN_LAYERS, NUM_NEURONS = 4, 32
SAMPLE_SIZE = 8192
SAMPLE_SEED = 20261125
# Initial temperature Y0 and ξ of the deterministic simulation used for the "at start" columns.
Y_AT_INITIAL_STATE = float(PARAMS["Y0"])
XI_AT_INITIAL_STATE = 0.1


def network_input(regime, logK, Z, Y, logR, λ3, logξ):
    """Assemble the network input of one regime exactly as its pde_rhs does.

    The column layouts repeat models/<Regime>.py (the line `X = tf.concat(...)`):
    post technology regimes take A_g'' in place of log R, pre damage regimes have no λ3.

    Parameters
    ----------
    regime : str
        Regime name.
    logK, Z, Y, logR, λ3, logξ : tf.Tensor
        State columns of shape (n, 1).

    Returns
    -------
    tf.Tensor
        Network input of shape (n, 6), (n, 7) or (n, 8), depending on the regime.
    """
    A_g_prime_prime = PARAMS["A_g_prime_prime"] * tf.ones_like(Y)
    layouts = {
        "PostDamagePostTech": [logK, Z, Y, λ3, A_g_prime_prime, logξ, logξ],
        "PreDamagePostTech": [logK, Z, Y, A_g_prime_prime, logξ, logξ],
        "PostDamageIntermTech": [logK, Z, Y, logR, λ3, logξ, logξ, logξ],
        "PostDamagePreTech": [logK, Z, Y, logR, λ3, logξ, logξ, logξ],
        "PreDamageIntermTech": [logK, Z, Y, logR, logξ, logξ, logξ],
        "PreDamagePreTech": [logK, Z, Y, logR, logξ, logξ, logξ],
    }
    return tf.concat(layouts[regime], axis=1)


def launch_parameters(export_folder, regime):
    """Rebuild the parameter dictionary the training script passes to the model class.

    Parameters
    ----------
    export_folder : pathlib.Path
        Folder with the regime subfolders of one run.
    regime : str
        Regime name.

    Returns
    -------
    dict
        Network configurations, paths of the upstream value networks and the
        training settings the constructor expects (the latter are not used here).
    """
    params = {"batch_size": 128, "learning_rates": [1e-5, 1e-3], "num_iterations": 1, "logging_frequency": 1,
              "verbose": False, "pretrained_path": None, "learning_rate_schedule_type": "warmup_cosine",
              "tensorboard": False, "export_folder": f"{export_folder}/{regime}", "job_name": str(export_folder)}
    for network_name in HIDDEN_LAYER_ACTIVATIONS:
        params[f"{network_name}_config"] = {
            "num_hiddens": [NUM_NEURONS] * NUM_HIDDEN_LAYERS, "use_bias": True,
            "activation": HIDDEN_LAYER_ACTIVATIONS[network_name], "dim": 1, "nn_name": network_name,
            "final_activation": OUTPUT_LAYER_ACTIVATIONS[network_name]}
    # The investment rates are bounded below by -1/θ, as in the training script.
    params["i_g_nn_config"]["final_activation"] = investment_rate_activation(PARAMS["θ_g"])
    params["i_d_nn_config"]["final_activation"] = investment_rate_activation(PARAMS["θ_d"])
    for upstream_regime in REGIMES_IN_SOLVE_ORDER:
        params[f"v_{upstream_regime}_nn_path"] = f"{export_folder}/{upstream_regime}/v_nn_checkpoint_{upstream_regime}"
    return params


def has_trained_networks(export_folder, regime):
    """Tell whether an export folder holds the value network of a regime and of every regime it loads.

    Checked before a model is built, because the model classes create their
    export folder and load the upstream value networks in the constructor.

    Parameters
    ----------
    export_folder : pathlib.Path
        Folder with the regime subfolders of one run.
    regime : str
        Regime name.

    Returns
    -------
    bool
        True if all the needed value network checkpoints exist.
    """
    needed = (regime,) + UPSTREAM_REGIMES[regime]
    return all((export_folder / name / f"v_nn_checkpoint_{name}.index").exists() for name in needed)


def load_model(export_folder, regime):
    """Instantiate the model class of one regime and load its trained networks.

    Parameters
    ----------
    export_folder : pathlib.Path
        Folder with the regime subfolders of one run.
    regime : str
        Regime name.

    Returns
    -------
    object
        Instance of models/<Regime>.py's model class with v_nn, i_g_nn, i_d_nn
        (and i_r_nn in regimes with R&D) restored from export_folder/<Regime>/.
    """
    model_class = getattr(importlib.import_module(regime), f"{regime}Model")
    model = model_class(launch_parameters(export_folder, regime))
    network_names = ["v_nn", "i_g_nn", "i_d_nn"] + (["i_r_nn"] if regime in REGIMES_WITH_RD else [])
    number_of_inputs = network_input(regime, *[tf.zeros((1, 1))] * 6).shape[1]
    for network_name in network_names:
        network = getattr(model, network_name)
        network.build((None, number_of_inputs))
        # expect_partial: the checkpoints hold weights only, no optimizer state is restored.
        network.load_weights(f"{export_folder}/{regime}/{network_name}_checkpoint_{regime}").expect_partial()
    return model


def evaluate_networks(model, regime, states):
    """Evaluate the value and control networks of one model.

    Parameters
    ----------
    model : object
        Model returned by load_model.
    regime : str
        Regime name.
    states : tuple of tf.Tensor
        The six state columns (logK, Z, Y, logR, λ3, logξ), each of shape (n, 1).

    Returns
    -------
    dict
        "v", "i_g", "i_d" and, in regimes with R&D, "i_r" (= I_r / K), arrays of shape (n, 1).
    """
    X = network_input(regime, *states)
    values = {"v": model.v_nn(X).numpy(), "i_g": model.i_g_nn(X).numpy(), "i_d": model.i_d_nn(X).numpy()}
    if regime in REGIMES_WITH_RD:
        # The network returns -log(I_r / K), as in pde_rhs.
        values["i_r"] = tf.exp(-model.i_r_nn(X)).numpy()
    return values


def initial_state():
    """Initial state of the deterministic simulation as six columns (logK, Z, Y, logR, λ3, logξ)."""
    columns = (math.log(PARAMS["K0"]), PARAMS["Z0"], Y_AT_INITIAL_STATE, math.log(PARAMS["R0"]), 0.0,
               math.log(XI_AT_INITIAL_STATE))
    return tuple(tf.constant([[column]], dtype=tf.float32) for column in columns)


def root_mean_square(array):
    """Root mean square of an array."""
    return float(np.sqrt(np.mean(np.square(array))))


def common_logK_max(runs):
    """Return the largest log K that lies in the training range of every run.

    Parameters
    ----------
    runs : dict
        Label -> export folder.

    Returns
    -------
    float
        Smallest logK_max among the runs.
    """
    return min(trained_logK_max(export_folder) for export_folder in runs.values())


def evaluate_regime(regime, runs):
    """Print the residual, level and distance tables of one regime for all runs.

    Parameters
    ----------
    regime : str
        Regime name.
    runs : dict
        Label -> export folder, the first entry is the reference.
    """
    models = {label: load_model(export_folder, regime) for label, export_folder in runs.items()}
    reference_label = next(iter(runs))
    # One common sample for all runs, drawn with the sampler of the model class. In log K it
    # covers only the range that every run was trained on, so no network is evaluated outside it.
    models[reference_label].params["logK_max"] = common_logK_max(runs)
    tf.random.set_seed(SAMPLE_SEED)
    states = models[reference_label].sample(batch_size=SAMPLE_SIZE)
    on_sample = {label: evaluate_networks(model, regime, states) for label, model in models.items()}
    at_start = {label: evaluate_networks(model, regime, initial_state()) for label, model in models.items()}
    names = list(on_sample[reference_label])

    print(f"## {regime}\n")
    print("| run | HJB residual | residuals FOC_d, FOC_g, FOC_r | " + " | ".join(f"mean {name}" for name in names)
          + " | " + " | ".join(f"{name} at start" for name in names) + " |")
    print("|---|---|---|" + "---|" * (2 * len(names)))
    for label, model in models.items():
        losses = [float(loss) for loss in model.objective_fn(*states, training=False)]
        # losses = (HJB, FOC_d, FOC_g, [FOC_r,] dv_dY penalty).
        focs = ", ".join(f"{loss:.1e}" for loss in losses[1:-1])
        means = " | ".join(f"{float(np.mean(on_sample[label][name])):.4g}" for name in names)
        starts = " | ".join(f"{float(at_start[label][name][0, 0]):.4g}" for name in names)
        print(f"| {label} | {losses[0]:.2e} | {focs} | {means} | {starts} |")
    print()
    print("| run vs " + reference_label + " | "
          + " | ".join(f"RMS difference {name} (relative)" for name in names) + " |")
    print("|---|" + "---|" * len(names))
    for label in list(runs)[1:]:
        cells = []
        for name in names:
            difference = root_mean_square(on_sample[label][name] - on_sample[reference_label][name])
            cells.append(f"{difference:.3g} ({difference / root_mean_square(on_sample[reference_label][name]):.1%})")
        print(f"| {label} | " + " | ".join(cells) + " |")
    print()


if __name__ == "__main__":
    arguments = sys.argv[1:]
    regimes = REGIMES_IN_SOLVE_ORDER
    if arguments and arguments[0] == "--regimes":
        regimes, arguments = tuple(arguments[1].split(",")), arguments[2:]
    if len(arguments) < 2 or any(regime not in REGIMES_IN_SOLVE_ORDER for regime in regimes):
        sys.exit(__doc__)
    labelled_runs = parse_labelled_folders(arguments)
    print(f"Sample of {SAMPLE_SIZE} states per regime with log K up to {common_logK_max(labelled_runs):g} "
          f"(the range every run was trained on), seed {SAMPLE_SEED}, model classes of {MODELS_FOLDER}. "
          f"Start = (K0, Z0, Y = {Y_AT_INITIAL_STATE}, R0, λ3 = 0, ξ = {XI_AT_INITIAL_STATE}).\n")
    for regime_name in regimes:
        if all(has_trained_networks(folder, regime_name) for folder in labelled_runs.values()):
            evaluate_regime(regime_name, labelled_runs)
        else:
            print(f"## {regime_name}\n\nskipped: not every run has trained networks for this regime\n")
