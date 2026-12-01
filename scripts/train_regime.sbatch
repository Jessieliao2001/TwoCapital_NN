#!/bin/bash
#SBATCH --account=pi-lhansen
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#
# Train one HJB regime on Mercury.
#
# Submitted by submit_run.sh, which sets the job name, the log file, the
# dependencies, the time limit, the number of CPUs and the variables RUN_FOLDER (folder of this run)
# and REGIME (for example PostDamagePostTech). The job runs the copy of the code
# that submit_run.sh placed in RUN_FOLDER/code and reads its parameters from
# RUN_FOLDER/output/run_parameters.txt, so later edits of the repository do not
# change a queued run.
#
# The training state is saved every checkpoint_frequency steps. A job that stops
# early (time limit, node failure) is continued with
# bash scripts/submit_run.sh RUN_NAME --resume

set -eo pipefail

: "${RUN_FOLDER:?RUN_FOLDER is not set}" "${REGIME:?REGIME is not set}"

# Python 3.12 with PyTorch.
source /project/lhansen/dl.sh

# Use exactly the CPUs that Slurm allocated to this job. The same seed repeats a run bit
# for bit only with the same number of threads, the same compile setting and the same type of CPU.
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"
# Plots are written to files: there is no display on a compute node.
export MPLBACKEND=Agg
# Keep the code copy free of cache files.
export PYTHONDONTWRITEBYTECODE=1
# Compiled training functions are built for the CPU of this node: keep them in a folder
# of this job on the node, never in a folder shared with nodes of another CPU type.
export TORCHINDUCTOR_CACHE_DIR="/tmp/torchinductor_${USER}_${SLURM_JOB_ID}"
# The compiler runs in this job's CPUs, not in a pool sized by the CPUs of the node.
export TORCHINDUCTOR_COMPILE_THREADS="$SLURM_CPUS_PER_TASK"
trap 'rm -rf "$TORCHINDUCTOR_CACHE_DIR"' EXIT

echo "job $SLURM_JOB_ID on $(hostname) with $SLURM_CPUS_PER_TASK CPUs"
echo "regime $REGIME, code $RUN_FOLDER/code, parameters $RUN_FOLDER/output/run_parameters.txt"
python -c "import sys, numpy, torch; print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'torch', torch.__version__)"
echo "program starts $(date)"
start_time=$(date +%s)

cd "$RUN_FOLDER/code"
# Record exactly which code and which parameters this job runs.
sha256sum solver/*.py "$RUN_FOLDER/output/run_parameters.txt"
python -u -m solver.train "$REGIME" "$RUN_FOLDER"

echo "program ends $(date), elapsed $(( $(date +%s) - start_time )) seconds"
