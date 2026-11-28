# Climate Change, Innovation, and Uncertainty: neural network HJB solver

Code for Barnett, Brock, Hansen, Hu and Huang, "A Deep Learning Analysis of Climate Change, Innovation, and Uncertainty". It solves the social planner's problem with dirty capital, green capital, R&D, a damage jump and a two stage technology jump. The value function and the controls of each of the six HJB regimes are neural networks (TensorFlow 2.15, Keras 2), trained with a Deep Galerkin and policy improvement scheme. The model equations are those of the paper and its appendix.

## Status

This branch starts from Haoyang Sun's last commit (1161a31, June 2026). Three things changed.

1. **The $\pi$ scaling on the intermediate to terminal technology jump is removed.** From the intermediate technology $A_g'$ the jump to $A_g''$ now has intensity $R/\varrho$. Before, the code used $\pi R/\varrho$. The probability $\pi$ still splits the first jump in the two pre technology regimes, into $(1-\pi) R/\varrho$ to $A_g'$ and $\pi R/\varrho$ to $A_g''$. The change is in four places:
   - `models/PostDamageIntermTech.py` and `models/PreDamageIntermTech.py` (the line that sets `J_g_prime_prime`),
   - `models/SimulationDeterministic.py` (simulation that starts in the intermediate technology),
   - `models/SimulationStochasticJumps.py` (second technology jump of the simulated paths).
2. **The repository was reorganized.** Removed from the working tree: the launch scripts of earlier parameter sweeps and their Slurm stage files, the notebooks, the experimental `models_dgm/`, two older stochastic simulators (`models/SimulationRandom*.py`), `exports/`, `reports/`, two audit tables, and the two notes `AGENTS.md` (a summary of the model equations) and `FIRST_JUMP_DENSITY.md`. The launch scripts were written for the Midway cluster (partition `caslake`, Midway modules) and do not run on Mercury. Everything remains in the history at commit 1161a31, for example `git show 1161a31:parallel_handle.sbatch`, and the earlier README with the commands for every analysis step is `git show 1161a31:README.md`. No model equation, parameter, network or loss was changed by the reorganization.

3. **The training range of $\log K$ is $[4, 8.5]$** (2026-11-26, `logK_max` in `models/params.py`). Before, it was $[4, 7]$. The simulation starts at $\log K_0 = 6.78$ and on $[4, 7]$ the simulated path left the range after about 17 years. Capital grows at about 1.3% per year before a technology jump and at up to 2.7% per year after one, so a 60 year path ends at about 7.6 without a jump (the deterministic simulation) and stays below about 8.4 with one. The other ranges are unchanged. Runs made before this change were trained on $[4, 7]$: each run records its range in `output/<Regime>/params.txt`, and the comparison tools read it from there.

Not changed yet: the parameters ($K_0 = 880$, $R_0 = 11.2$, $\varrho = 746.67$, $\delta = 0.01$).

## Layout

| Path | Content |
|---|---|
| `models/` | The six HJB regimes (one file each), the networks and optimizers (`feedforward_subnet.py`), the parameters (`params.py`), the deterministic simulation and its figures, the stochastic simulation |
| `scripts/` | Launch settings, Slurm job scripts for Mercury, and tools to compare runs |
| `analysis/` | Haoyang's analysis tools (densities, social value of R&D, residual audit). Carried over, only the path of the repository root was adjusted. Each has `--help`, and their use is described in the earlier README (`git show 1161a31:README.md`, Part II). Some defaults point to output folders that do not exist here, so pass the folders explicitly. `audit_trained_networks.py` samples the current range of `models/params.py`, also for runs trained on $[4, 7]$, whose residuals are then overstated |
| `pretrained/` | Trained networks, not in git (see `pretrained/README.md`): `nber_legacy` is the warm start of every training run, `two_stage_tech_base` holds the networks of December 2025 behind the current figures of the paper. On Mercury they are in `/project/lhansen/TwoCapital_DL/repo/pretrained/`. A fresh clone needs a copy of that folder |

The six regimes and the order in which they are solved (a regime loads the value networks of the regimes it can jump to):

| Regime file | Damage | Technology | Loads |
|---|---|---|---|
| `PostDamagePostTech.py` | realized | $A_g''$ | nothing |
| `PostDamageIntermTech.py` | realized | $A_g'$ | PostDamagePostTech |
| `PreDamagePostTech.py` | not yet | $A_g''$ | PostDamagePostTech |
| `PostDamagePreTech.py` | realized | $A_g$ | PostDamagePostTech, PostDamageIntermTech |
| `PreDamageIntermTech.py` | not yet | $A_g'$ | PreDamagePostTech, PostDamageIntermTech |
| `PreDamagePreTech.py` | not yet | $A_g$ | PreDamagePostTech, PreDamageIntermTech, PostDamagePreTech |

## Running on Mercury

One command submits the six training jobs as a dependency chain and the deterministic simulation after them:

```bash
cd /project/lhansen/TwoCapital_DL/repo
bash scripts/submit_run.sh RUN_TAG
```

`RUN_TAG` names a new folder under `/project/lhansen/TwoCapital_DL/runs/` (set `RUNS_ROOT` in `scripts/launch_settings.sh` to change the place):

| Path in the run folder | Content |
|---|---|
| `code/` | Copy of `models/` and `scripts/` taken at submission. The jobs run this copy. `GIT_STATE.txt` and `uncommitted.diff` record which state of the repository it is. The warm start weights are not copied: the jobs read `pretrained/nber_legacy` of the repository when they start |
| `output/<Regime>/` | Trained networks, `training_history.csv`, loss figures, `params.txt` |
| `output/SimulationDeterministic/`, `output/SimulationDeterministicPlot/` | Simulated paths as text files, figures (`RD.png`, `E.png`, `I_d.png`, `I_g.png` and others) |
| `logs/` | One log per job, `job_ids.tsv` |

Each regime is one job with 4 CPUs and 1,000,000 iterations. On a free node a regime takes 50 minutes to 2 hours 40 minutes and the whole chain about five and a half to six hours. On a busy node it can take twice as long. The networks of a regime are saved only when its training ends.

The files under `/project/lhansen/TwoCapital_DL/` belong to one user. To run from your own clone, set `RUNS_ROOT` to a folder of yours.

To check that a result does not depend on the learning rate of the control networks, submit a second run that differs only in that rate (four regimes with R&D, default $4\times10^{-5}$):

```bash
bash scripts/submit_run.sh --control-learning-rate 10e-4 RUN_TAG_OTHER_RATE
```

Two runs of the earlier range $[4, 7]$ that differed only in this rate gave different simulated paths (known issue 1), so a result should be read only if both rates agree.

A short test of the whole chain (2000 iterations per regime, a few minutes):

```bash
bash scripts/submit_run.sh smoke_test 2000 500 00:30:00
```

The environment is `source /project/lhansen/tf.sh` (Python 3.11, tensorflow-cpu 2.15.1). The job scripts source it themselves.

## Settings

All launch settings are in `scripts/launch_settings.sh`. They are those of Haoyang's launcher with the learning rates chosen on 2026-11-25:

| Setting | Value |
|---|---|
| Networks | 4 hidden layers, 32 neurons |
| Batch size, iterations | 128, 1,000,000 |
| Learning rate, value network | $10^{-5}$ |
| Learning rate, control networks | $4\times10^{-5}$ in the four regimes with R&D (`--control-learning-rate` replaces it for one run), $4\times10^{-3}$ in the two post technology regimes |
| Training ranges | $\log K \in [4, 8.5]$, $Z \in [0.01, 0.99]$, $Y \in [0, 4]$, $\log R \in [1, 6]$, $\lambda_3 \in [0, 1/3]$, $\log \xi \in [-3, 5]$ (`models/params.py`) |
| Schedule | warmup then cosine decay |
| Start | `pretrained/nber_legacy` (networks of the earlier four regime model) |
| Simulation | $\xi \in \{0.05, 0.1, 0.3, 148.6\}$ (148.6 stands for no robustness concerns), $Y_0 = 1.2$, 60 years, monthly steps |

The model parameters are in `models/params.py`.

## Comparing runs

The tools take `LABEL=EXPORT_FOLDER` arguments, where the export folder is the `output/` folder of a run: `summarize_runs.py` one or more, `plot_run_comparison.py` one to three, `evaluate_weights.py` two or more (the first is the reference). `compare_simulation_outputs.py` takes two `SimulationDeterministic` folders. Run them on the login node after `source /project/lhansen/tf.sh`.

```bash
RUNS=/project/lhansen/TwoCapital_DL/runs
# Losses, simulated series at years 0, 10, 30, 60, and the year log K leaves the range of each run
python scripts/summarize_runs.py "with pi=$RUNS/haoyang_unchanged_2026-11-25/output/B_launcher_full" "no pi=$RUNS/RUN_TAG/output"
# One figure with the simulated paths of up to six runs, for one value of xi
python scripts/plot_run_comparison.py 0.100 ~/comparison.png "with pi=$RUNS/haoyang_unchanged_2026-11-25/output/B_launcher_full" "no pi=$RUNS/RUN_TAG/output"
# HJB and first order condition residuals and network values on a common sample
python scripts/evaluate_weights.py "no pi=$RUNS/RUN_TAG/output" "with pi=$RUNS/haoyang_unchanged_2026-11-25/output/B_launcher_full"
# Series by series difference of two deterministic simulations
python scripts/compare_simulation_outputs.py FOLDER_OURS/SimulationDeterministic FOLDER_REFERENCE/SimulationDeterministic
```

`evaluate_weights.py` uses the equations of this branch and draws its sample only where every run was trained (in $\log K$, up to the smallest upper end among the runs). Networks trained with the $\pi$ scaling show a large HJB residual in the two intermediate technology regimes there, because the equation changed.

## Paper figures

The figures of Section 5 of the paper (R&D, emissions, dirty and green investment, the distribution histograms) come from `models/SimulationDeterministic.py` and `models/SimulationDeterministicPlot.py`. Two points to keep in mind when comparing with the paper:

- `tech_jump_prob` and `dmg_jump_prob` are first jump probabilities under competing risks (the probability that the first jump has occurred by year $t$ and is of that type). With $\widetilde\lambda_{d,t}$ and $\widetilde\lambda_{g,t}$ the distorted damage and technology jump intensities along the simulated path, each summed over its destinations, and $S_t = \exp\big[-\int_0^t (\widetilde\lambda_{d,\tau} + \widetilde\lambda_{g,\tau})\, d\tau\big]$ the probability of no jump before $t$, they are $\int_0^t \widetilde\lambda_{d,\tau} S_\tau\, d\tau$ and $\int_0^t \widetilde\lambda_{g,\tau} S_\tau\, d\tau$, and their sum is $1 - S_t$. They are not $1 - \exp(-\int_0^t \mathcal J\, ds)$ for each jump taken alone.
- The appendix figures by uncertainty channel (capital, climate, damage, technology) and the stochastic appendix figures have no generating code in this repository, at this or at any earlier commit.

## Known issues

1. **Retraining does not return the networks of December 2025.** The code that trained them is not in git. Two runs of commit 1161a31 that differ only in the control learning rate ($10^{-3}$ and $4\times10^{-5}$) gave different simulated paths, with the same HJB residual. The outputs of those runs are in `/project/lhansen/TwoCapital_DL/runs/haoyang_unchanged_2026-11-25/`.
2. **The upper edge of the $\log K$ range has no boundary condition.** The networks are trained on interior points only, and capital flows out through the upper edge, so nothing pins the value function there. On the earlier range $[4, 7]$ the simulation started 0.22 below the edge and left the range after 16 to 24 years, and the dirty investment rate near the edge differed across training runs (0.048 to 0.071 at the starting point for the same equations). The range is now $[4, 8.5]$, chosen so that the 60 year paths stay inside (to be confirmed on networks trained on the new range). Whether that is enough is to be checked by comparing two control learning rates (see Running on Mercury). Two things to watch on the wider range: the HJB residual is dominated by the largest $\log K$, where the simulated paths do not go, and the best step is chosen by that residual. And the warm start networks give negative consumption at a few points above $\log K = 8$ in the regimes with R&D. A training step whose batch contains such a point trains only the constraint penalty. In a test of `PreDamagePreTech` this was repaired within about 3000 steps. It shows in `training_history.csv` as first order condition residuals of order $10^4$.
3. **Two equation fixes of 2026-11-28.** Runs up to `no_pi_logK8.5_rate1e-3_repeat_2026-11-27` were trained before them. First, in the three post damage regimes (`models/PostDamagePostTech.py`, `PostDamageIntermTech.py`, `PostDamagePreTech.py`) the temperature distortion `h_y` used the slope $\lambda_1 + \lambda_2 Y$ of $\log N$, while the term `v_logN_term` a few lines below used $\lambda_1 + \lambda_2 Y + \lambda_3 (Y - \bar y)$. `h_y` now uses the second form. Second, the drift of $\log R$ carried $+\frac{1}{2}\sigma_r^2$ where the paper has $-\frac{1}{2}\sigma_r^2$, in the four regimes with R&D, in `models/SimulationStochasticJumps.py` and in `analysis/compute_svrd_decomposition.py`. It is now $-\frac{1}{2}\sigma_r^2$ everywhere. `scripts/evaluate_weights.py` uses the equations of this folder, so the residual it reports for an earlier run refers to the corrected equations. To get the residual under the equations a run was trained with, use the code copy in its run folder.
