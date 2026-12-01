# Climate Change, Innovation, and Uncertainty: neural network HJB solver

Code for Barnett, Brock, Hansen, Hu and Huang, "A Deep Learning Analysis of Climate Change, Innovation, and Uncertainty". The value function and the controls of each of the six HJB regimes are neural networks.

The solver is written in PyTorch (`solver/`). The TensorFlow code it was ported from is on the branch `tf_cleanup_noPie`.

## Layout

| Path | Content |
|---|---|
| `solver/regimes.py` | The six regimes: what differs between them and the order in which they are solved |
| `solver/params.py` | Reads the parameters of a run |
| `solver/hjb.py` | The equations |
| `solver/train.py` | Networks, losses, optimizer, training |
| `solver/simulate_deterministic.py` | Deterministic simulation |
| `scripts/submit_run.sh` | Submits a run. Its first lines hold every parameter of a run |
| `scripts/` (other files) | The two Slurm job scripts, the figures of the simulation, tools to compare runs |
| `pretrained/nber_legacy_npz/` | Warm start weights, not in git |

## Running on Mercury

```bash
cd /project/lhansen/TwoCapital_DL/repo
bash scripts/submit_run.sh RUN_NAME
```

This submits the six training jobs as a dependency chain and the deterministic simulation after them. The run folder is `/project/lhansen/TwoCapital_DL/runs/RUN_NAME`.

To change a parameter, edit the block at the top of `scripts/submit_run.sh`, or pass it on the command line:

```bash
bash scripts/submit_run.sh RUN_NAME --set control_learning_rate=1e-5
```

To continue a run whose jobs stopped early:

```bash
bash scripts/submit_run.sh RUN_NAME --resume
```

## Output of a run

| Path in the run folder | Content |
|---|---|
| `output/run_parameters.txt` | The parameters the run used |
| `output/<Regime>/weights_best.npz` | Trained networks of the regime |
| `output/<Regime>/training_history.csv` | Validation residuals during training |
| `output/SimulationDeterministic/`, `output/SimulationDeterministicPlot/` | Simulated paths and figures |
| `code/`, `logs/` | Copy of the code the jobs ran, job logs |
