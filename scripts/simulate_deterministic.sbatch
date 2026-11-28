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
# Submitted by submit_run.sh with the variable RUN_FOLDER. The simulator
# writes SimulationDeterministic/ and SimulationDeterministicPlot/ into
# RUN_FOLDER/output, next to the six regime folders.

set -eo pipefail

: "${RUN_FOLDER:?RUN_FOLDER is not set}"

source "$RUN_FOLDER/code/scripts/launch_settings.sh"
source /project/lhansen/tf.sh

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TF_NUM_INTRAOP_THREADS="$SLURM_CPUS_PER_TASK"
export TF_NUM_INTEROP_THREADS="$SLURM_CPUS_PER_TASK"
export MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1

export_folder="$RUN_FOLDER/output"

# Every regime must have finished training before the simulation makes sense.
for regime in "${REGIMES_IN_SOLVE_ORDER[@]}"; do
    if [ ! -f "$export_folder/$regime/v_nn_checkpoint_$regime.index" ]; then
        echo "missing trained value network of $regime in $export_folder" >&2
        exit 1
    fi
done

export SIMULATION_XIS="${SIMULATION_XIS:-$DEFAULT_SIMULATION_XIS}"
export SIMULATION_Y0="${SIMULATION_Y0:-$DEFAULT_SIMULATION_Y0}"
export SIMULATION_T="${SIMULATION_T:-$DEFAULT_SIMULATION_T}"
export SIMULATION_DT="${SIMULATION_DT:-$DEFAULT_SIMULATION_DT}"

echo "job $SLURM_JOB_ID on $(hostname), export folder $export_folder"
echo "xi $SIMULATION_XIS, Y0 $SIMULATION_Y0, T $SIMULATION_T, dt $SIMULATION_DT"
for variable in "${MODEL_OVERRIDE_VARIABLES[@]}"; do
    echo "override variable $variable=${!variable:-<unset>}"
done

cd "$RUN_FOLDER/code"
# Record exactly which code this job runs.
sha256sum models/SimulationDeterministic.py models/SimulationDeterministicPlot.py \
    models/PreDamagePreTech.py models/feedforward_subnet.py models/params.py
python3 -u models/SimulationDeterministic.py "$export_folder"
python3 -u models/SimulationDeterministicPlot.py "$export_folder"
echo "simulation and figures finished $(date)"
