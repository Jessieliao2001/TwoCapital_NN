#!/bin/bash
#SBATCH --account=pi-lhansen
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=0-02:00:00
#
# Deterministic simulation (no realized jumps, no Brownian draws) and its
# figures for the six trained regimes of one run.
#
# Submitted by submit_run.sh with the variable RUN_FOLDER. The simulation
# writes SimulationDeterministic/ and SimulationDeterministicPlot/ into
# RUN_FOLDER/output, next to the six regime folders.

set -eo pipefail

: "${RUN_FOLDER:?RUN_FOLDER is not set}"

source /project/lhansen/dl.sh

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1

cd "$RUN_FOLDER/code"

# Every regime must have finished training before the simulation makes sense.
solve_order="$(python -m solver.regimes order)"
for regime in $solve_order; do
    if [ ! -f "$RUN_FOLDER/output/$regime/weights_best.npz" ]; then
        echo "missing trained weights of $regime in $RUN_FOLDER/output" >&2
        exit 1
    fi
done

echo "job $SLURM_JOB_ID on $(hostname), run folder $RUN_FOLDER"
# Record exactly which code and which parameters this job runs.
sha256sum solver/*.py scripts/plot_deterministic_simulation.py "$RUN_FOLDER/output/run_parameters.txt"
python -u -m solver.simulate_deterministic "$RUN_FOLDER"
python -u scripts/plot_deterministic_simulation.py "$RUN_FOLDER/output"
echo "simulation and figures finished $(date)"
