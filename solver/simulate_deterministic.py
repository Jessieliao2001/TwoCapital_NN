"""Deterministic simulation: the path of the state when no jump is realized and no shock is drawn.

Run as the simulation entry point (PyTorch environment, from the folder that holds solver/):

    python -u -m solver.simulate_deterministic RUN_FOLDER

The program reads RUN_FOLDER/output/run_parameters.txt and the trained weights of the
six regimes, and writes one folder per xi of p.simulation_xis:

    RUN_FOLDER/output/SimulationDeterministic/SimulationOutputs_ξ_<xi>/<series>.txt

with one text file per series, one line per month, and quick plots of the path. The
path starts at (K0, Z0, Y0, R0) in the regime before both jumps and follows the drifts
under the baseline measure with the trained controls. Along the path the program also
records the drift distortions and the distorted jump intensities, and from them the
probability and the density of the first jump.
"""
import pathlib
import sys

import numpy as np
import torch

from . import hjb
from .params import read_run_parameters
from .regimes import REGIMES, active_jumps
from .train import WEIGHTS_BEST, RegimeModel

# The path starts before both jumps.
INITIAL_REGIME = "PreDamagePreTech"
# Climate sensitivities of 144 climate models (in thousandths), for the plot of their distorted distribution.
CLIMATE_SENSITIVITY_FILE = pathlib.Path(__file__).resolve().parent / "model144.csv"


def load_model(output_folder, p):
    """Build the model of the initial regime and load its trained weights.

    Parameters
    ----------
    output_folder : pathlib.Path
        Output folder of the run, with one folder per regime.
    p : Params

    Returns
    -------
    RegimeModel
        Of INITIAL_REGIME, with its own networks and, as continuations, the value
        networks of the regimes it can jump to.
    """
    model = RegimeModel(REGIMES[INITIAL_REGIME], p, output_folder)
    model.load_weights(output_folder / INITIAL_REGIME / WEIGHTS_BEST)
    return model


def exclusive_cumsum(x):
    """Cumulative sum that excludes the current entry.

    Parameters
    ----------
    x : Tensor
        Shape (points,).

    Returns
    -------
    Tensor
        Entry i is the sum of the entries of x before i, entry 0 is zero.
    """
    return torch.cat([torch.zeros_like(x[:1]), torch.cumsum(x, dim=0)[:-1]])


def first_jump_statistics(damage_intensity, tech_intensity, dt):
    """Probability and density of the first jump along the path, with damage and technology as competing risks.

    With lambda_d and lambda_g the distorted damage and technology intensities,
    S(t) = exp(-integral of (lambda_d + lambda_g)) is the probability of no jump before t.
    The probability of a first jump in [t, t + dt) is S(t)(1 - exp(-(lambda_d + lambda_g) dt)),
    split between the two kinds in proportion to their intensities. Conditional densities
    divide by the probability of a jump before the horizon.

    Parameters
    ----------
    damage_intensity, tech_intensity : Tensor
        Shape (points,), one entry per grid point of the path.
    dt : float

    Returns
    -------
    dict
        Name -> Tensor of shape (points,), and "horizon_jump_probability" as a scalar.
    """
    total_intensity = damage_intensity + tech_intensity
    survival = torch.exp(-exclusive_cumsum(total_intensity * dt))
    interval_probability = survival * (1.0 - torch.exp(-total_intensity * dt))
    # The last grid point is the horizon: no interval starts there.
    interval_probability = torch.cat([interval_probability[:-1], torch.zeros_like(interval_probability[-1:])])
    positive = total_intensity > 0.0
    zeros = torch.zeros_like(total_intensity)
    damage_share = torch.where(positive, damage_intensity / total_intensity, zeros)
    tech_share = torch.where(positive, tech_intensity / total_intensity, zeros)
    damage_probability = damage_share * interval_probability
    tech_probability = tech_share * interval_probability
    horizon_probability = torch.sum(interval_probability)
    any_jump = bool(horizon_probability > 0.0)

    def conditional(x, per_year=False):
        """Divide by the probability of a jump before the horizon (and by dt for a density), zero if there is none."""
        if not any_jump:
            return torch.zeros_like(x)
        return x / (horizon_probability * dt) if per_year else x / horizon_probability

    damage_cumulative, tech_cumulative = exclusive_cumsum(damage_probability), exclusive_cumsum(tech_probability)
    return {
        "damage_intensity": damage_intensity, "tech_intensity": tech_intensity, "total_intensity": total_intensity,
        "survival": survival, "any_jump_probability": 1.0 - survival,
        "horizon_jump_probability": horizon_probability,
        "damage_subdensity": damage_probability / dt, "tech_subdensity": tech_probability / dt,
        "conditional_damage_density": conditional(damage_probability, per_year=True),
        "conditional_tech_density": conditional(tech_probability, per_year=True),
        "damage_type_probability": damage_share, "tech_type_probability": tech_share,
        "damage_cumulative": damage_cumulative, "tech_cumulative": tech_cumulative,
        "conditional_damage_cumulative": conditional(damage_cumulative),
        "conditional_tech_cumulative": conditional(tech_cumulative),
    }


def simulate_path(model, p, xi):
    """Simulate the deterministic path for one xi and compute every series that is written.

    Each month the state moves by its drift under the baseline measure times dt, with
    the controls of the networks at the current state. Z is kept inside
    [p.simulation_Z_margin, 1 - p.simulation_Z_margin]. The control series are stored one
    step behind the state: entry i holds the controls at state i - 1, which produced the
    step to state i (entry 0 holds the controls at the initial state).

    Parameters
    ----------
    model : RegimeModel
        From load_model.
    p : Params
    xi : float
        Robustness parameter of the path.

    Returns
    -------
    dict
        Series name (the file name without .txt) -> numpy array.
    """
    spec, dt = model.spec, p.simulation_dt
    num_points = int(np.round(p.simulation_T / dt)) + 1
    jumps = active_jumps(spec, p.pi)

    def column(value):
        """One state entry as a single precision tensor of shape (1, 1)."""
        return torch.tensor([[value]], dtype=torch.float32)

    state = hjb.State(torch.log(column(p.K0)), column(p.Z0), column(p.Y0), torch.log(column(p.R0)),
                      column(0.0), torch.log(column(xi)))

    def jump_distortions(state, v):
        """Distortion g of every active jump at one state: a tuple per jump, as evaluate_jump_targets."""
        xi_now = torch.exp(state.log_xi)
        return [[hjb.jump_distortion(v_after, v, xi_now) for v_after in values_of_jump]
                for values_of_jump in model.evaluate_jump_targets(state)]

    with torch.no_grad():
        v, controls = model.evaluate(state)
        states, stored_controls, distortions_g = [state], [controls], [jump_distortions(state, v)]
        for _ in range(1, num_points):
            drift_logK, drift_Z, drift_Y, drift_logR = hjb.state_drifts(spec, p, state, controls)
            state = hjb.State(state.logK + drift_logK * dt,
                              torch.clamp(state.Z + drift_Z * dt, p.simulation_Z_margin, 1.0 - p.simulation_Z_margin),
                              state.Y + drift_Y * dt,
                              state.logR + drift_logR * dt,
                              state.lambda_3, state.log_xi)
            states.append(state)
            stored_controls.append(controls)
            v, controls = model.evaluate(state)
            distortions_g.append(jump_distortions(state, v))

    # The whole path as one batch: columns of shape (points, 1).
    path = hjb.State(*(torch.cat(columns) for columns in zip(*states)))
    path_controls = hjb.Controls(*(torch.cat(columns) for columns in zip(*stored_controls)))
    i_g, i_d, i_r = (values.reshape(-1) for values in path_controls)

    # Drift distortions along the path, from the derivatives of v.
    leaf = hjb.State(*(values.clone().requires_grad_(name in ("logK", "Z", "Y", "logR"))
                       for name, values in zip(hjb.State._fields, path)))
    v_path, _ = model.evaluate(leaf)
    h = hjb.distortions(spec, p, leaf, hjb.value_derivatives(v_path, leaf, spec.has_rd, create_graph=False))
    logK, Z, Y, logR, lambda_3, log_xi = (values.reshape(-1) for values in path)
    K, R = torch.exp(logK), torch.exp(logR)

    # Distorted intensities, grouped into technology and damage.
    zeros = torch.zeros_like(R)
    g_of_share = {"pi": zeros, "one_minus_pi": zeros}
    tech_intensity, damage_intensity, g_damage = zeros, zeros, None
    for position, jump in enumerate(jumps):
        g = torch.cat([torch.cat(point[position], dim=1) for point in distortions_g])   # (points, realizations)
        if jump.event == "technology":
            g_of_share[jump.share] = g.reshape(-1)
            tech_intensity = tech_intensity + g.reshape(-1) * hjb.technology_intensity(jump.share, logR, p)
        else:
            # The L realizations of the damage jump are equally likely: the grouped distortion is their mean.
            g_damage = g
            damage_intensity = torch.mean(g, dim=1) * hjb.damage_intensity(Y, p)
    first_jump = first_jump_statistics(damage_intensity, tech_intensity, dt)

    # Quantities over output. Output over capital is A_d (1 - Z) + A_g Z with the green productivity of the regime.
    A_g = getattr(p, spec.A_g)
    output_per_capital = p.A_d * (1.0 - Z) + A_g * Z
    c = hjb.consumption(spec, p, path, path_controls).reshape(-1)

    series = {
        "t": np.arange(num_points, dtype=float) * dt,
        "logK": logK, "Z": Z, "Y": Y, "logR": logR, "λ3": lambda_3, "logξ": log_xi,
        "K": K, "R": R, "ξ": torch.exp(log_xi),
        "i_g": i_g, "i_d": i_d, "i_r": i_r,
        "I_g": K * Z * i_g, "I_d": K * (1.0 - Z) * i_d, "I_r": K * i_r,
        "E": hjb.emissions(p, path).reshape(-1), "c": c, "C": c * K,
        "Output": output_per_capital * K, "ConsumptionOutputRatio": c / output_per_capital,
        "RD": i_r / output_per_capital,
        "DirtyInvestment": (1.0 - Z) * i_d / output_per_capital, "GreenInvestment": Z * i_g / output_per_capital,
        "y_consumption": output_per_capital * K,
        "h_d": h.h_d.reshape(-1), "h_g": h.h_g.reshape(-1), "h_y": h.h_y.reshape(-1), "h_r": h.h_r.reshape(-1),
        "tech_jump_prob": first_jump["tech_cumulative"], "dmg_jump_prob": first_jump["damage_cumulative"],
        "tech_jump_density": first_jump["conditional_tech_density"],
        "dmg_jump_density": first_jump["conditional_damage_density"],
        "tech_jump_subdensity": first_jump["tech_subdensity"], "dmg_jump_subdensity": first_jump["damage_subdensity"],
        "conditional_tech_jump_density": first_jump["conditional_tech_density"],
        "conditional_dmg_jump_density": first_jump["conditional_damage_density"],
        "conditional_tech_jump_prob": first_jump["conditional_tech_cumulative"],
        "conditional_dmg_jump_prob": first_jump["conditional_damage_cumulative"],
        "first_jump_type_tech_prob": first_jump["tech_type_probability"],
        "first_jump_type_dmg_prob": first_jump["damage_type_probability"],
        "tech_jump_intensity": first_jump["tech_intensity"], "dmg_jump_intensity": first_jump["damage_intensity"],
        "total_jump_intensity": first_jump["total_intensity"],
        "first_jump_survival": first_jump["survival"], "any_jump_prob": first_jump["any_jump_probability"],
        "first_jump_horizon_prob": first_jump["horizon_jump_probability"].reshape(1),
        "g_interm": g_of_share["one_minus_pi"], "g_post": g_of_share["pi"],
    }
    series = {name: values.detach().numpy() if isinstance(values, torch.Tensor) else values
              for name, values in series.items()}

    # Distorted probabilities at the last point of the path: of the L damage realizations, and
    # of the two destinations of the first technology jump (A_g(l') with 1 - pi, A_g(l'') with pi).
    final_g_damage = g_damage[-1].numpy()
    series["lambda3_grid"] = np.array(p.lambda_3_values, dtype=float)
    series["lambda3_weights_distorted"] = final_g_damage / final_g_damage.sum()
    baseline_tech = np.array([1.0 - p.pi, p.pi])
    weighted = baseline_tech * np.array([float(series["g_interm"][-1]), float(series["g_post"][-1])])
    series["tech_baseline_at_Agprime"] = baseline_tech
    series["tech_distorted_at_Agprime"] = weighted / weighted.sum() if weighted.sum() > 0.0 else baseline_tech.copy()
    return series


def write_series(folder, series, xi, dt):
    """Write every series to <folder>/<name>.txt, and the mass of the conditional first jump densities.

    Parameters
    ----------
    folder : pathlib.Path
        Folder of one xi.
    series : dict
        From simulate_path.
    xi, dt : float
    """
    folder.mkdir(parents=True, exist_ok=True)
    for name, values in series.items():
        np.savetxt(folder / f"{name}.txt", np.asarray(values))
    # The two conditional densities must integrate to one over the horizon.
    damage_mass = float(np.sum(series["conditional_dmg_jump_density"] * dt))
    tech_mass = float(np.sum(series["conditional_tech_jump_density"] * dt))
    accounting = {"horizon_first_jump_probability": float(series["first_jump_horizon_prob"][0]),
                  "damage_conditional_mass": damage_mass, "technology_conditional_mass": tech_mass,
                  "total_conditional_mass": damage_mass + tech_mass,
                  "damage_percent": 100.0 * damage_mass, "technology_percent": 100.0 * tech_mass,
                  "integration_error": damage_mass + tech_mass - 1.0}
    with open(folder / "first_jump_density_accounting.txt", "w") as accounting_file:
        accounting_file.write(f"xi = {xi}\ndt = {dt}\n")
        for key, value in accounting.items():
            accounting_file.write(f"{key}: {value:.12g}\n")
    print(f"first jump by the horizon (xi = {xi}): damage {accounting['damage_percent']:.6f}%, "
          f"technology {accounting['technology_percent']:.6f}%, "
          f"integration error {accounting['integration_error']:.3e}", flush=True)


def plot_path(folder, series, p):
    """Write the quick plots of one path: one line plot per series, and three distorted distributions.

    The plot of the climate models also writes theta_ell_baseline_x1000.txt and
    theta_ell_weights_uniform.txt (the 144 climate sensitivities and their uniform weights).

    Parameters
    ----------
    folder : pathlib.Path
        Folder of one xi. The .png files are written there.
    series : dict
        From simulate_path.
    p : Params
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dt = p.simulation_dt
    unit_interval = (0, 1)
    # Series name, title, limits of the vertical axis.
    line_plots = (
        ("logK", r"$\log K$", None), ("Z", r"$Z$", unit_interval), ("Y", r"$Y$", None), ("logR", r"$\log R$", None),
        ("i_g", r"$i_g$", None), ("i_d", r"$i_d$", None), ("i_r", r"$i_r$", None), ("E", "Emissions", None),
        ("ConsumptionOutputRatio", "Consumption as % of Output (C/Y)", None),
        ("tech_jump_prob", "Technology First-Jump Cumulative Incidence", unit_interval),
        ("dmg_jump_prob", "Damage First-Jump Cumulative Incidence", unit_interval),
        ("tech_jump_density", "Technology First-Jump Density", None),
        ("dmg_jump_density", "Damage First-Jump Density", None),
        ("conditional_tech_jump_density", "Technology Density Conditional on a First Jump by Horizon", None),
        ("conditional_dmg_jump_density", "Damage Density Conditional on a First Jump by Horizon", None),
        ("conditional_tech_jump_prob", "Conditional Cumulative Probability: Technology First Jump", unit_interval),
        ("conditional_dmg_jump_prob", "Conditional Cumulative Probability: Damage First Jump", unit_interval),
        ("first_jump_type_tech_prob", "Probability First Jump Is Technology Given Its Time", unit_interval),
        ("first_jump_type_dmg_prob", "Probability First Jump Is Damage Given Its Time", unit_interval),
        ("h_y", r"$h_Y$", None), ("h_d", r"$h_d$", None), ("h_g", r"$h_g$", None), ("h_r", r"$h_r$", None),
    )
    for name, title, limits in line_plots:
        values = series[name] * 100.0 if name == "ConsumptionOutputRatio" else series[name]
        plt.figure()
        plt.plot(series["t"], values)
        plt.xlabel("Years")
        if "Density Conditional on a First Jump" in title:
            title = f"{title}\narea = {float(np.sum(values * dt)):.4f}"
        plt.title(title)
        if limits is not None:
            plt.ylim(*limits)
        plt.savefig(folder / f"{name}.png")
        plt.close()

    # Damage realizations: baseline weights 1/L against the distorted weights at the last point.
    grid, distorted = series["lambda3_grid"], series["lambda3_weights_distorted"]
    bin_edges = np.linspace(grid.min(), grid.max(), grid.size + 1)
    plt.figure()
    plt.hist(grid, weights=np.ones(grid.size) / grid.size, bins=bin_edges, label="Baseline",
             color="C3", alpha=0.5, ec="darkgrey")
    plt.hist(grid, weights=distorted, bins=bin_edges, label="Distorted", color="C0", alpha=0.5, ec="darkgrey")
    plt.title("Distorted Probability of Damage Models")
    plt.xlabel(r"$\lambda_3$")
    plt.legend()
    plt.xlim([grid.min(), grid.max()])
    plt.ylim([0, 0.6])
    plt.savefig(folder / "Dmg_Dist.png")
    plt.close()

    # Climate models: the sensitivities shifted by varsigma h_y at the last point.
    theta_ell = (np.loadtxt(CLIMATE_SENSITIVITY_FILE, encoding="utf-8-sig") / 1000).astype(np.float32)
    uniform_weights = np.ones_like(theta_ell) / len(theta_ell)
    shift = p.varsigma * series["h_y"][-1]
    bins = np.linspace(0.8, 3.0, 16)
    plt.figure()
    plt.hist(1000.0 * theta_ell, weights=uniform_weights, bins=bins, label="Baseline",
             color="C3", alpha=0.5, density=True, ec="darkgrey")
    plt.hist(1000.0 * (theta_ell + shift), weights=uniform_weights, bins=bins, label="Distorted",
             color="C0", alpha=0.5, density=True, ec="darkgrey")
    plt.title("Distorted Probability of Climate Models")
    plt.xlabel("Climate Sensitivity")
    plt.xlim(0.8, 3.0)
    plt.ylim(0, 1.3)
    plt.legend()
    plt.savefig(folder / "Climate_Dist.png")
    plt.close()
    np.savetxt(folder / "theta_ell_baseline_x1000.txt", 1000.0 * theta_ell)
    np.savetxt(folder / "theta_ell_weights_uniform.txt", uniform_weights)

    # Destinations of the first technology jump: A_g(l') on the left, A_g(l'') on the right.
    positions = np.array([p.A_g_prime, p.A_g_prime_prime])
    span = abs(positions[1] - positions[0])
    width = 0.02 if span == 0.0 else max(0.02, 0.08 * span)
    plt.figure()
    plt.bar(positions, series["tech_baseline_at_Agprime"], width=width, label="Baseline",
            color="C3", alpha=0.6, ec="darkgrey")
    plt.bar(positions, series["tech_distorted_at_Agprime"], width=width, label="Distorted",
            color="C0", alpha=0.6, ec="darkgrey")
    plt.xticks(positions, [f"A_g'={positions[0]:.3f}", f"A_g''={positions[1]:.3f}"])
    plt.ylim(0, 1.0)
    plt.title("Distorted Probability of Technology Models")
    plt.xlabel(r"$A'_g$ positions (interm at left, post at right)")
    plt.legend()
    plt.savefig(folder / "Tech_Dist_bar_at_Agprime.png")
    plt.close()


def main(arguments=None):
    """Simulate the run named on the command line: python -m solver.simulate_deterministic RUN_FOLDER."""
    arguments = sys.argv[1:] if arguments is None else arguments
    if len(arguments) != 1:
        sys.exit("usage: python -m solver.simulate_deterministic RUN_FOLDER")
    run_folder = pathlib.Path(arguments[0])
    p = read_run_parameters(run_folder)
    output_folder = run_folder / "output"
    model = load_model(output_folder, p)
    simulation_folder = output_folder / "SimulationDeterministic"
    simulation_folder.mkdir(parents=True, exist_ok=True)
    with open(simulation_folder / "first_jump_density_specification.txt", "w") as specification:
        specification.write(
            "Grouped path-conditional competing-risk density\n"
            "lambda_damage = sum_l g_l J_d_l\n"
            "lambda_technology = sum_k g_k J_g_k\n"
            "survival = exp(-integral(lambda_damage + lambda_technology) dt)\n"
            "damage_subdensity = lambda_damage * survival\n"
            "technology_subdensity = lambda_technology * survival\n"
            "horizon_jump_probability = 1 - survival(H)\n"
            "conditional_damage_density = damage_subdensity / horizon_jump_probability\n"
            "conditional_technology_density = technology_subdensity / horizon_jump_probability\n"
            "conditional_damage_cumulative = damage_cumulative / horizon_jump_probability\n"
            "conditional_technology_cumulative = technology_cumulative / horizon_jump_probability\n"
            "damage_type_probability = damage_subdensity / (damage_subdensity + technology_subdensity)\n"
            "technology_type_probability = technology_subdensity / (damage_subdensity + technology_subdensity)\n"
            "initial_tech_regime = pre\n"
            f"tech_jump_probability_pi = {p.pi}\n"
            f"tech_jump_intensity_scale = {p.tech_jump_intensity_scale}\n"
            "one_tech_jump_mode = False\n"
            f"initial_temperature_Y0 = {p.Y0}\n")
    for xi in p.simulation_xis:
        print(f"simulating xi = {xi}", flush=True)
        series = simulate_path(model, p, xi)
        folder = simulation_folder / f"SimulationOutputs_ξ_{xi:.3f}"
        write_series(folder, series, xi, p.simulation_dt)
        plot_path(folder, series, p)


if __name__ == "__main__":
    main()
