#!/bin/bash
# Submit one full run: the six regime training jobs as a dependency chain,
# followed by the deterministic simulation.
#
# Usage: bash scripts/submit_run.sh [--control-learning-rate RATE] RUN_TAG [NUM_ITERATIONS LOGGING_FREQUENCY TIME_LIMIT]
#   --control-learning-rate RATE
#                      optional, learning rate of the control networks in the four
#                      regimes with R&D, written like 10e-4 (default 40e-6, see
#                      scripts/launch_settings.sh). For a second run that checks
#                      whether a result depends on this rate.
#   RUN_TAG            name of the run folder, created under RUNS_ROOT
#                      (see scripts/launch_settings.sh)
#   NUM_ITERATIONS     optional, only for a short test of the chain (default 1000000)
#   LOGGING_FREQUENCY  optional, only for a short test (default 1000)
#   TIME_LIMIT         optional Slurm time limit per regime (default 1-00:00:00)
#
# The script copies models/ and scripts/ into RUN_FOLDER/code and the jobs run
# that copy. Each regime is one Slurm job with 4 CPUs. A regime starts only
# after the regimes whose trained value networks it loads have finished
# successfully. The job ids are written to RUN_FOLDER/logs/job_ids.tsv.

set -eo pipefail

usage="usage: submit_run.sh [--control-learning-rate RATE] RUN_TAG [NUM_ITERATIONS LOGGING_FREQUENCY TIME_LIMIT]"
control_learning_rate_override=""
if [ "${1:-}" = "--control-learning-rate" ]; then
    control_learning_rate_override="${2:?$usage}"
    shift 2
    # The regime scripts read the rate with float(), in the notation of the launcher (10e-4).
    if [[ ! "$control_learning_rate_override" =~ ^[1-9][0-9]*(\.[0-9]+)?e-[0-9]+$ ]]; then
        echo "RATE must look like 10e-4 or 4e-5, got: $control_learning_rate_override" >&2
        exit 1
    fi
fi
run_tag="${1:?$usage}"
num_iterations_override="${2:-}"
logging_frequency_override="${3:-}"
time_limit="${4:-1-00:00:00}"

if [ "$#" -gt 4 ]; then
    echo "too many arguments. $usage" >&2
    exit 1
fi
# The tag becomes a folder name, a Slurm job name and part of a log file name.
if [[ ! "$run_tag" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "RUN_TAG must start with a letter or digit and contain only letters, digits, dot, underscore and hyphen: $run_tag" >&2
    echo "$usage" >&2
    exit 1
fi
# A misplaced option would otherwise travel to the jobs as a number of iterations.
for count in "$num_iterations_override" "$logging_frequency_override"; do
    if [ -n "$count" ] && [[ ! "$count" =~ ^[1-9][0-9]*$ ]]; then
        echo "NUM_ITERATIONS and LOGGING_FREQUENCY must be positive integers, got: $count" >&2
        echo "$usage" >&2
        exit 1
    fi
done
if [[ ! "$time_limit" =~ ^([0-9]+-)?[0-9]{1,2}(:[0-9]{2}){0,2}$ ]]; then
    echo "TIME_LIMIT must look like 1-00:00:00 or 00:30:00, got: $time_limit" >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$REPO_ROOT/scripts/launch_settings.sh"

# The jobs inherit the environment of this shell. Refuse to submit if a
# variable that changes the model, the training or the simulation is set.
# The same holds for sbatch's own input variables (SBATCH_PARTITION and so on).
for variable in "${MODEL_OVERRIDE_VARIABLES[@]}" SIMULATION_XIS SIMULATION_Y0 SIMULATION_T SIMULATION_DT \
        NUM_ITERATIONS_OVERRIDE LOGGING_FREQUENCY_OVERRIDE CONTROL_LEARNING_RATE_WITH_RD_OVERRIDE \
        $(compgen -v SBATCH_ || true); do
    if [ -n "${!variable+set}" ]; then
        echo "$variable is set in this shell (value: '${!variable}'); unset it before submitting" >&2
        exit 1
    fi
done

if [ ! -d "$REPO_ROOT/pretrained/nber_legacy" ]; then
    echo "warm start weights are missing: $REPO_ROOT/pretrained/nber_legacy (see pretrained/README.md)" >&2
    exit 1
fi

run_folder="$RUNS_ROOT/$run_tag"
mkdir -p "$RUNS_ROOT"
# mkdir without -p fails if the folder exists, so two submissions cannot share a tag.
if ! mkdir "$run_folder" 2> /dev/null; then
    echo "run folder $run_folder already exists (or cannot be created), choose another RUN_TAG" >&2
    exit 1
fi
log_folder="$run_folder/logs"
mkdir "$run_folder/code" "$log_folder"

declare -A job_id_of_regime
# If a step below fails, say how to remove what is already there.
trap 'echo "submission failed; remove the run folder with: rm -r \"$run_folder\"" >&2
      if [ "${#job_id_of_regime[@]}" -gt 0 ]; then echo "and cancel the queued jobs with: scancel ${job_id_of_regime[*]}" >&2; fi' ERR

# Copy the code the jobs will run, and record which state of the repository it is.
cp -r "$REPO_ROOT/models" "$REPO_ROOT/scripts" "$run_folder/code/"
find "$run_folder/code" -name __pycache__ -prune -exec rm -r {} +
{
    echo "repository $REPO_ROOT"
    echo "commit $(git -C "$REPO_ROOT" rev-parse HEAD) on branch $(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD)"
    echo "files that differ from that commit (git status --short):"
    git -C "$REPO_ROOT" status --short
} > "$run_folder/code/GIT_STATE.txt"
git -C "$REPO_ROOT" diff HEAD -- models scripts > "$run_folder/code/uncommitted.diff"

printf 'job\tjob_id\tdepends_on\n' > "$log_folder/job_ids.tsv"

submit_job() {
    # Submit one job of this run and print its job id.
    #
    # Inputs: $1 job name suffix, $2 dependency job ids separated by ":" (may
    #         be empty), $3 sbatch file in the code copy, $4 time limit (empty:
    #         the one in the sbatch file), then VARIABLE=value pairs for the
    #         environment of the job.
    # Output: the Slurm job id on stdout.
    local name="$1" dependency_ids="$2" sbatch_file="$3" job_time_limit="$4"
    shift 4
    local dependency_options=() time_options=()
    if [ -n "$dependency_ids" ]; then
        dependency_options=(--dependency="afterok:$dependency_ids" --kill-on-invalid-dep=yes)
    fi
    if [ -n "$job_time_limit" ]; then
        time_options=(--time="$job_time_limit")
    fi
    # The job variables travel in the environment of sbatch. TMPDIR of the
    # login shell must not leak into the job (Slurm sets its own).
    env -u TMPDIR RUN_FOLDER="$run_folder" REPO_ROOT="$REPO_ROOT" "$@" \
        sbatch --parsable \
        --job-name="${run_tag}_${name}" \
        --output="$log_folder/${name}_%j.out" \
        "${dependency_options[@]}" "${time_options[@]}" \
        --export=ALL \
        "$run_folder/code/scripts/$sbatch_file"
}

for regime in "${REGIMES_IN_SOLVE_ORDER[@]}"; do
    # Translate the regimes this one depends on into their Slurm job ids.
    dependency_ids=""
    for dependency in $(regime_dependencies "$regime"); do
        dependency_ids="${dependency_ids:+$dependency_ids:}${job_id_of_regime[$dependency]}"
    done
    job_id=$(submit_job "$regime" "$dependency_ids" train_regime.sbatch "$time_limit" \
        REGIME="$regime" \
        CONTROL_LEARNING_RATE_WITH_RD_OVERRIDE="$control_learning_rate_override" \
        NUM_ITERATIONS_OVERRIDE="$num_iterations_override" \
        LOGGING_FREQUENCY_OVERRIDE="$logging_frequency_override")
    job_id_of_regime[$regime]="$job_id"
    printf '%s\t%s\t%s\n' "$regime" "$job_id" "${dependency_ids:-none}" | tee -a "$log_folder/job_ids.tsv"
done

# The simulation starts from PreDamagePreTech, the last regime of the chain.
last_job_id="${job_id_of_regime[PreDamagePreTech]}"
simulation_job_id=$(submit_job deterministic_simulation "$last_job_id" simulate_deterministic.sbatch "")
printf '%s\t%s\t%s\n' deterministic_simulation "$simulation_job_id" "$last_job_id" | tee -a "$log_folder/job_ids.tsv"
echo "run folder: $run_folder"
