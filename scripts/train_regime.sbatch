#!/bin/bash
#SBATCH --account=pi-lhansen
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#
# Train one HJB regime on Mercury.
#
# Submitted by submit_run.sh, which sets the job name, the log file, the
# dependencies and the variables RUN_FOLDER (folder of this run), REGIME (for
# example PostDamagePostTech) and REPO_ROOT (for the warm start weights).
# The job runs the copy of the code that submit_run.sh placed in
# RUN_FOLDER/code, so later edits of the repository do not change a queued run.
#
# The regime scripts save weights only once, after the last iteration. A job
# that hits the time limit leaves no weights.

set -eo pipefail

: "${RUN_FOLDER:?RUN_FOLDER is not set}" "${REGIME:?REGIME is not set}" "${REPO_ROOT:?REPO_ROOT is not set}"

source "$RUN_FOLDER/code/scripts/launch_settings.sh"
set_launch_settings "$REGIME"

# Python 3.11 with tensorflow-cpu 2.15.1 (Keras 2 checkpoints).
source /project/lhansen/tf.sh

# Use exactly the CPUs that Slurm allocated to this job. These lines also
# replace the single thread values that tf.sh sets on the login node.
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TF_NUM_INTRAOP_THREADS="$SLURM_CPUS_PER_TASK"
export TF_NUM_INTEROP_THREADS="$SLURM_CPUS_PER_TASK"
# Plots are written to files; there is no display on a compute node.
export MPLBACKEND=Agg
# Keep the code copy free of cache files.
export PYTHONDONTWRITEBYTECODE=1
# Four regime warm start weights (not in git, see pretrained/README.md).
export NBER_PRETRAINED_FOLDER="$REPO_ROOT/pretrained/nber_legacy"

export_folder="$RUN_FOLDER/output"
mkdir -p "$export_folder"

echo "job $SLURM_JOB_ID on $(hostname) with $SLURM_CPUS_PER_TASK CPUs"
echo "regime $REGIME, code $RUN_FOLDER/code, export folder $export_folder"
echo "iterations $num_iterations, logging frequency $logging_frequency, learning rates $learning_rates, schedule $learning_rate_schedule_type"
for variable in "${MODEL_OVERRIDE_VARIABLES[@]}"; do
    echo "override variable $variable=${!variable:-<unset>}"
done
python -c "import sys, numpy, tensorflow; print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'tensorflow', tensorflow.__version__)"
echo "program starts $(date)"
start_time=$(date +%s)

cd "$RUN_FOLDER/code"
# Record exactly which code this job runs.
sha256sum "models/${REGIME}.py" models/feedforward_subnet.py models/params.py
python -u "models/${REGIME}.py" "$export_folder" "$batch_size" "$num_iterations" \
    "$pretrained_folder" "$logging_frequency" "$learning_rates" \
    "$hidden_layer_activations" "$output_layer_activations" \
    "$num_hidden_layers" "$num_neurons" "$learning_rate_schedule_type" "$foldername"

echo "program ends $(date), elapsed $(( $(date +%s) - start_time )) seconds"
