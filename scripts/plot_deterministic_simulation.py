"""Figures of the deterministic simulation of one run, all values of xi in one plot per series.

Usage: python scripts/plot_deterministic_simulation.py EXPORT_FOLDER

EXPORT_FOLDER is the output folder of a run. The script reads only the text files in
EXPORT_FOLDER/SimulationDeterministic/SimulationOutputs_ξ_<xi>/ (every xi folder found
there) and writes to EXPORT_FOLDER/SimulationDeterministicPlot/:

    <series>.png                        one plot per series with one line per xi
    SimulationOutputs_ξ_<xi>/*.png      copies of the quick plots of each path
    first_jump_density_accounting.txt   mass of the first jump densities, one row per xi

Before plotting it rewrites, inside each xi folder, the first jump probabilities and
densities under both conditionings and the consumption to output ratio, from the
series stored there.
"""
import glob
import os
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# The value of xi that stands for the case without robustness concern. Its curve is labelled infinity.
XI_WITHOUT_ROBUSTNESS = 148.6
COLOURS = ["purple", "orange", "b", "r", "g", "k", "c", "m"]

TITLES = {
    "E":               "Emission",
    "RD":              r'R&D investment as % of Output $(I_k/Y)$',
    "I_d":             r'Dirty investment $(I_d)$',
    "DirtyInvestment": r'Dirty investment as % of Output $(I_d/Y)$',
    "I_g":             r'Green investment $(I_g)$',
    "GreenInvestment": r'Green investment as % of Output $(I_g/Y)$',
    "ConsumptionOutputRatio": r'Consumption as % of Output $(C/Y)$',
    "tech_jump_prob":  "Technology first-jump cumulative incidence",
    "dmg_jump_prob":   "Damage first-jump cumulative incidence",
    "any_jump_prob":   "Probability that any first jump has occurred",
    "tech_jump_density": "Technology first-jump density conditional on first jump by horizon",
    "dmg_jump_density":  "Damage first-jump density conditional on first jump by horizon",
    "tech_jump_subdensity": "Technology first-jump subdensity",
    "dmg_jump_subdensity":  "Damage first-jump subdensity",
    "conditional_tech_jump_density": "Technology density conditional on a first jump by year 60",
    "conditional_dmg_jump_density": "Damage density conditional on a first jump by year 60",
    "conditional_tech_jump_prob": "Conditional cumulative probability: technology first jump",
    "conditional_dmg_jump_prob": "Conditional cumulative probability: damage first jump",
    "first_jump_type_tech_prob": "Probability first jump is technology, conditional on its time",
    "first_jump_type_dmg_prob": "Probability first jump is damage, conditional on its time",
    "tech_jump_intensity": "Grouped distorted technology jump intensity",
    "dmg_jump_intensity":  "Grouped distorted damage jump intensity",
    "total_jump_intensity": "Total grouped distorted jump intensity",
}
# Series plotted in percent.
PERCENT_SERIES = {"RD", "DirtyInvestment", "GreenInvestment", "ConsumptionOutputRatio"}
# Series whose legend shows the area under the curve.
DENSITY_SERIES = {"tech_jump_density", "dmg_jump_density", "conditional_tech_jump_density",
                  "conditional_dmg_jump_density"}
# Series with a vertical axis from 0 to 1.
UNIT_INTERVAL_SERIES = {"conditional_tech_jump_prob", "conditional_dmg_jump_prob",
                        "first_jump_type_tech_prob", "first_jump_type_dmg_prob"}
# Series plotted, in this order.
SERIES = ["E", "RD", "I_d", "DirtyInvestment", "I_g", "GreenInvestment",
          "ConsumptionOutputRatio",
          "tech_jump_prob", "dmg_jump_prob", "any_jump_prob",
          "tech_jump_density", "dmg_jump_density",
          "tech_jump_subdensity", "dmg_jump_subdensity",
          "conditional_tech_jump_density", "conditional_dmg_jump_density",
          "conditional_tech_jump_prob", "conditional_dmg_jump_prob",
          "first_jump_type_tech_prob", "first_jump_type_dmg_prob",
          "tech_jump_intensity", "dmg_jump_intensity", "total_jump_intensity"]


def read_values(file_path):
    """Read one series from a text file.

    Parameters
    ----------
    file_path : str

    Returns
    -------
    numpy.ndarray
        One dimensional, one entry per line of the file.
    """
    return np.loadtxt(file_path, ndmin=1)


def xi_label(xi):
    """Return the legend label of one xi (a float) as text, infinity for XI_WITHOUT_ROBUSTNESS."""
    if abs(xi - XI_WITHOUT_ROBUSTNESS) < 1e-10:
        return r'$\xi$ = $\infty$'
    return rf'$\xi$ = {xi:g}'


def xi_configurations(data_dir):
    """List the xi folders found in the simulation folder, by increasing xi.

    Returns
    -------
    list of tuple
        (folder name, colour, legend label) of each xi.
    """
    folders = sorted(glob.glob(os.path.join(data_dir, "SimulationOutputs_ξ_*")),
                     key=lambda folder: float(folder.rsplit("_", 1)[-1]))
    return [(os.path.basename(folder), COLOURS[position % len(COLOURS)], xi_label(float(folder.rsplit("_", 1)[-1])))
            for position, folder in enumerate(folders)]


def write_conditional_jump_probabilities(xi_folder):
    """Derive first-jump probabilities and densities under both conditionings.

    Parameters
    ----------
    xi_folder : str
        Folder of one xi. Reads the subdensities, the cumulative probabilities and t.txt there
        and rewrites first_jump_type_*.txt, conditional_*.txt and first_jump_density_accounting.txt.
        Returns without writing if the needed files are missing.
    """
    damage_path = os.path.join(xi_folder, "dmg_jump_subdensity.txt")
    tech_path = os.path.join(xi_folder, "tech_jump_subdensity.txt")
    if not os.path.exists(damage_path) or not os.path.exists(tech_path):
        damage_path = os.path.join(xi_folder, "dmg_jump_density.txt")
        tech_path = os.path.join(xi_folder, "tech_jump_density.txt")
    if not os.path.exists(damage_path) or not os.path.exists(tech_path):
        return

    damage = read_values(damage_path)
    tech = read_values(tech_path)
    count = min(damage.size, tech.size)
    damage = damage[:count]
    tech = tech[:count]
    total = damage + tech
    type_damage = np.divide(
        damage, total, out=np.zeros_like(damage), where=total > 0
    )
    type_tech = np.divide(
        tech, total, out=np.zeros_like(tech), where=total > 0
    )
    np.savetxt(os.path.join(xi_folder, "first_jump_type_dmg_prob.txt"), type_damage)
    np.savetxt(os.path.join(xi_folder, "first_jump_type_tech_prob.txt"), type_tech)

    damage_cumulative_path = os.path.join(xi_folder, "dmg_jump_prob.txt")
    tech_cumulative_path = os.path.join(xi_folder, "tech_jump_prob.txt")
    if not os.path.exists(damage_cumulative_path) or not os.path.exists(tech_cumulative_path):
        return
    damage_cumulative = read_values(damage_cumulative_path)[:count]
    tech_cumulative = read_values(tech_cumulative_path)[:count]
    horizon_probability = damage_cumulative[-1] + tech_cumulative[-1]
    if horizon_probability <= 0:
        conditional_damage_cumulative = np.zeros_like(damage_cumulative)
        conditional_tech_cumulative = np.zeros_like(tech_cumulative)
        conditional_damage_density = np.zeros_like(damage)
        conditional_tech_density = np.zeros_like(tech)
    else:
        conditional_damage_cumulative = damage_cumulative / horizon_probability
        conditional_tech_cumulative = tech_cumulative / horizon_probability
        conditional_damage_density = damage / horizon_probability
        conditional_tech_density = tech / horizon_probability
    np.savetxt(
        os.path.join(xi_folder, "conditional_dmg_jump_prob.txt"),
        conditional_damage_cumulative,
    )
    np.savetxt(
        os.path.join(xi_folder, "conditional_tech_jump_prob.txt"),
        conditional_tech_cumulative,
    )
    np.savetxt(
        os.path.join(xi_folder, "conditional_dmg_jump_density.txt"),
        conditional_damage_density,
    )
    np.savetxt(
        os.path.join(xi_folder, "conditional_tech_jump_density.txt"),
        conditional_tech_density,
    )
    t_path = os.path.join(xi_folder, "t.txt")
    if os.path.exists(t_path):
        t = read_values(t_path)[:count]
        dt = float(np.mean(np.diff(t))) if t.size > 1 else 1.0
        damage_mass = float(np.sum(conditional_damage_density[:count] * dt))
        tech_mass = float(np.sum(conditional_tech_density[:count] * dt))
        total_mass = damage_mass + tech_mass
        with open(os.path.join(xi_folder, "first_jump_density_accounting.txt"), "w") as f:
            f.write(f"horizon_first_jump_probability: {horizon_probability:.12g}\n")
            f.write(f"damage_conditional_mass: {damage_mass:.12g}\n")
            f.write(f"technology_conditional_mass: {tech_mass:.12g}\n")
            f.write(f"total_conditional_mass: {total_mass:.12g}\n")
            f.write(f"damage_percent: {100.0 * damage_mass:.12g}\n")
            f.write(f"technology_percent: {100.0 * tech_mass:.12g}\n")
            f.write(f"integration_error: {total_mass - 1.0:.12g}\n")


def write_consumption_output_ratio(xi_folder):
    """Derive total consumption, output, and C/Y from the stored series, and plot C/Y.

    Parameters
    ----------
    xi_folder : str
        Folder of one xi. Reads c.txt, K.txt and Output.txt there and rewrites C.txt, Output.txt,
        ConsumptionOutputRatio.txt and ConsumptionOutputRatio.png.
    """
    c_per_capital_path = os.path.join(xi_folder, "c.txt")
    capital_path = os.path.join(xi_folder, "K.txt")
    output_path = os.path.join(xi_folder, "Output.txt")
    if not os.path.exists(output_path):
        output_path = os.path.join(xi_folder, "y_consumption.txt")
    if not all(os.path.exists(path) for path in (c_per_capital_path, capital_path, output_path)):
        return

    c_per_capital = read_values(c_per_capital_path)
    capital = read_values(capital_path)
    output = read_values(output_path)
    count = min(c_per_capital.size, capital.size, output.size)
    consumption = c_per_capital[:count] * capital[:count]
    output = output[:count]
    ratio = np.divide(
        consumption, output, out=np.zeros_like(consumption), where=output != 0
    )
    np.savetxt(os.path.join(xi_folder, "C.txt"), consumption)
    np.savetxt(os.path.join(xi_folder, "Output.txt"), output)
    np.savetxt(os.path.join(xi_folder, "ConsumptionOutputRatio.txt"), ratio)
    plt.figure()
    plt.plot(read_values(os.path.join(xi_folder, "t.txt"))[:count], ratio * 100.0)
    plt.xlabel("Years")
    plt.ylabel("Percent")
    plt.title("Consumption as % of Output (C/Y)")
    plt.tight_layout()
    plt.savefig(os.path.join(xi_folder, "ConsumptionOutputRatio.png"))
    plt.close()


def plot_series(txt_name, data_dir, plot_dir, xi_configs):
    """Plot one series with one line per xi and save it to the plot folder. Skipped if no xi has the series.

    Parameters
    ----------
    txt_name : str
        Series name, the file name without .txt.
    data_dir, plot_dir : str
        Simulation folder and plot folder of the run.
    xi_configs : list of tuple
        From xi_configurations.
    """
    plt.figure(figsize=(10, 6))
    plotted = False
    for subfolder, color, label in xi_configs:
        xi_folder = os.path.join(data_dir, subfolder)
        file_path = os.path.join(data_dir, subfolder, f'{txt_name}.txt')
        t_path = os.path.join(xi_folder, 't.txt')
        if not os.path.exists(file_path) or not os.path.exists(t_path):
            continue
        values = read_values(file_path)
        times = read_values(t_path)
        count = min(values.size, times.size)
        values = values[:count]
        times = times[:count]
        if txt_name in PERCENT_SERIES:
            values = values * 100
        curve_label = label
        if txt_name in DENSITY_SERIES and count > 1:
            dt = float(np.mean(np.diff(times)))
            area = float(np.sum(values * dt))
            curve_label = f"{label} (area={area:.4f})"
        plt.plot(times, values, color=color, label=curve_label, linewidth=5)
        plotted = True

    if not plotted:
        plt.close()
        return

    plt.title(TITLES.get(txt_name, txt_name), fontsize=16)
    plt.xlabel('Year', fontsize=16)
    plt.ylabel('Percent' if txt_name in PERCENT_SERIES else 'Value', fontsize=16)
    if txt_name in UNIT_INTERVAL_SERIES:
        plt.ylim(0, 1)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.legend(fontsize=14)
    plt.tight_layout()

    save_path = os.path.join(plot_dir, f'{txt_name}.png')
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved plot: {save_path}")


def write_accounting_summary(data_dir, plot_dir, xi_configs):
    """Collect first_jump_density_accounting.txt of every xi into one table in the plot folder.

    Parameters
    ----------
    data_dir, plot_dir : str
        Simulation folder and plot folder of the run.
    xi_configs : list of tuple
        From xi_configurations.
    """
    with open(os.path.join(plot_dir, "first_jump_density_accounting.txt"), "w") as summary:
        summary.write("xi,horizon_first_jump_probability,damage_percent,technology_percent,"
                      "total_conditional_mass,integration_error\n")
        for subfolder, _, label in xi_configs:
            accounting_path = os.path.join(data_dir, subfolder, "first_jump_density_accounting.txt")
            if not os.path.exists(accounting_path):
                continue
            values = {}
            with open(accounting_path, "r") as f:
                for line in f:
                    if ":" not in line:
                        continue
                    key, value = line.split(":", 1)
                    try:
                        values[key.strip()] = float(value.strip())
                    except ValueError:
                        pass
            summary.write(
                f"{label},"
                f"{values.get('horizon_first_jump_probability', np.nan):.12g},"
                f"{values.get('damage_percent', np.nan):.12g},"
                f"{values.get('technology_percent', np.nan):.12g},"
                f"{values.get('total_conditional_mass', np.nan):.12g},"
                f"{values.get('integration_error', np.nan):.12g}\n"
            )
            print(
                f"First-jump density accounting {label}: "
                f"damage={values.get('damage_percent', np.nan):.6f}%, "
                f"technology={values.get('technology_percent', np.nan):.6f}%, "
                f"total_mass={values.get('total_conditional_mass', np.nan):.12f}, "
                f"integration_error={values.get('integration_error', np.nan):.3e}"
            )


def main(export_folder):
    """Rewrite the derived series of every xi, plot every series, copy the quick plots, write the summary.

    Parameters
    ----------
    export_folder : str
        Output folder of a run, with SimulationDeterministic/ inside.
    """
    data_dir = os.path.join(export_folder, 'SimulationDeterministic')
    plot_dir = os.path.join(export_folder, 'SimulationDeterministicPlot')
    os.makedirs(plot_dir, exist_ok=True)
    xi_configs = xi_configurations(data_dir)

    for subfolder, _, _ in xi_configs:
        write_conditional_jump_probabilities(os.path.join(data_dir, subfolder))
    for subfolder, _, _ in xi_configs:
        write_consumption_output_ratio(os.path.join(data_dir, subfolder))
    for txt_name in SERIES:
        plot_series(txt_name, data_dir, plot_dir, xi_configs)

    # Copy the quick plots of each xi folder next to the comparison plots.
    for subfolder, _, _ in xi_configs:
        dest_folder = os.path.join(plot_dir, subfolder)
        os.makedirs(dest_folder, exist_ok=True)
        for fig_file in glob.glob(os.path.join(data_dir, subfolder, '*.png')):
            shutil.copy2(fig_file, dest_folder)

    write_accounting_summary(data_dir, plot_dir, xi_configs)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
