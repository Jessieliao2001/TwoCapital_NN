#!/bin/bash
# Submit one full run: the six regime training jobs as a dependency chain,
# followed by the deterministic simulation and its figures.
#
# Usage: bash scripts/submit_run.sh RUN_NAME [--set name=value ...]
#        bash scripts/submit_run.sh RUN_NAME --resume [--set runs_root=FOLDER]
#
#   RUN_NAME          name of the run folder, created under runs_root (see the block below)
#   --set name=value  replace one value of the parameter block for this run, for example
#                     --set control_learning_rate=1e-5 --set pi=0.1. The name must be in the block.
#   --resume          continue an existing run whose jobs stopped (time limit, node failure):
#                     regimes that already have weights_best.npz are skipped, the others
#                     continue from their saved training state, with the code copy and the
#                     parameters the run was submitted with. Refused while a job of the run
#                     is still queued or running. If the run was submitted with
#                     --set runs_root=FOLDER, give the same --set again.
#
# The script copies solver/ and scripts/ into RUN_FOLDER/code and the jobs run that
# copy. It writes the parameter block below to RUN_FOLDER/output/run_parameters.txt,
# and the programs read their parameters from that file and from nowhere else.

set -eo pipefail

# ================= BEGIN RUN PARAMETERS =================
# Every parameter of a run. The Python code holds no value and no default.
# After "#": the symbol of the paper, then a few words.

# Initial state of the simulation
K0=880                          # K_0
Z0=0.7                          # Z_0
Y0=1.2                          # Y_0
R0=11.2                         # R_0

# Sampling ranges of the states
logK_min=4.0                    # lower end of log K
logK_max=8.5                    # upper end of log K
Z_min=0.01                      # lower end of Z
Z_max=0.99                      # upper end of Z
Y_min=0.0                       # lower end of Y
Y_max=4.0                       # upper end of Y
logR_min=1.0                    # lower end of log R
logR_max=6.0                    # upper end of log R
lambda_3_min=0                  # lower end of λ_3
lambda_3_max=1/3                # upper end of λ_3
log_xi_min=-3.0                 # lower end of log ξ
log_xi_max=5.0                  # upper end of log ξ

# Technology
A_d=0.1303                      # A_d
A_g=0.1085                      # A_g
A_g_prime=0.1303                # A_g(ℓ')
A_g_prime_prime=0.1567          # A_g(ℓ'')
pi=0.04                         # π, probability that the first technology jump goes straight to A_g(ℓ'')
varrho=746.67                   # ϱ
tech_jump_intensity_scale=1.0   # not in the paper: factor on the technology jump intensity R/ϱ

# Preferences, capital and R&D
delta=0.01                      # δ
alpha_d=-0.035                  # α_d
Gamma_d=0.060                   # Γ_d
theta_d=16.7                    # θ_d
sigma_d=0.01                    # σ_d
alpha_g=-0.035                  # α_g
Gamma_g=0.060                   # Γ_g
theta_g=16.7                    # θ_g
sigma_g=0.01                    # σ_g
zeta=0.0                        # ζ
psi_0=0.10583                   # ψ_0
psi_1=0.5                       # ψ_1
sigma_r=0.0078                  # σ_r (written σ_κ in the parameter table of the paper)

# Climate and damages
theta_bar=0.00186               # θ̄
eta=0.291                       # η
varsigma=0.002232               # ς
lambda_1=0.00017675             # λ_1
lambda_2=0.0044                 # λ_2
L=5                             # L, number of damage realizations
lambda_3_values=0,1/12,1/6,1/4,1/3   # λ_3(ℓ), ℓ = 1, ..., L
r_1=1.5                         # r_1
r_2=0.36                        # r_2
y_lower=1.5                     # y̲
y_upper=2.5                     # ȳ

# Networks. The four names are in the order: value network, i_g, i_d, i_r.
num_hidden_layers=4             # hidden layers per network
num_neurons=32                  # units per hidden layer
hidden_activations=swish,tanh,tanh,softplus                     # activation of the hidden layers
output_activations=softplus,bounded_tanh,bounded_tanh,softplus  # activation of the output layer
batch_norm_epsilon=1e-6         # constant inside the batch normalisation layers

# Training
seed=random                     # random seed: "random" draws one at submission, or give an integer
batch_size=128                  # points per training step
num_iterations=1000000          # training steps per regime
logging_frequency=1000          # steps between two validations
value_learning_rate=1e-5        # learning rate of the value network
control_learning_rate=4e-5      # learning rate of the control networks, the four regimes with R&D
control_learning_rate_post_tech=4e-3   # learning rate of the control networks, the two regimes after the last technology jump
warmup_fraction=0.01            # share of the steps over which the learning rate rises linearly, then cosine decay to 0
gradient_clip_norm=1.0          # gradients of one update are scaled down to this joint norm
adam_beta_1=0.9                 # Adam
adam_beta_2=0.999               # Adam
adam_epsilon=1e-7               # Adam
log_argument_floor=1e-8         # floor of c and of 1 + θ i inside logarithms, and threshold of the constraint branch
penalty_offset=1e-7             # constant added to every penalty before its root mean square
validation_batch_size=1024      # points per validation batch
validation_batches=4            # batches per validation
validation_control_weight=5.0   # weight of the first order condition residuals in the validation score
checkpoint_frequency=50000      # steps between two saves of the training state
pretrained_folder=pretrained/nber_legacy_npz   # warm start weights (a relative path is taken from the repository, the record holds the absolute path)

# Simulation
simulation_xis=0.05,0.1,0.3,148.6   # ξ of the simulated paths (148.6 stands for no robustness concern)
simulation_T=60                 # years
simulation_dt=1/12              # step in years
simulation_Z_margin=1e-6        # the simulated Z is kept inside [margin, 1 - margin]

# Slurm, folders and execution. A run repeats bit for bit with the same seed only if the number of threads,
# compile_training and the type of CPU of the nodes are the same (compiled code is built for the CPU it runs on).
runs_root=/project/lhansen/TwoCapital_DL/runs   # folder under which every run gets its own folder
time_limit=1-00:00:00           # Slurm time limit of one regime
compile_training=yes            # compile the functions of a training step (several times faster, same formulas, results differ by rounding)
compile_tolerance=1e-3          # the compiled functions are used only if their losses on a trial batch agree with the uncompiled ones to this share of the value loss. Otherwise, or if compiling fails, the job trains uncompiled and says so in training_functions.txt
cpus_per_task=1                 # CPUs of one training job, which is also its number of threads. One thread is fastest: the networks are small
# ================== END RUN PARAMETERS ==================

usage="usage: submit_run.sh RUN_NAME [--set name=value ...] | submit_run.sh RUN_NAME --resume [--set runs_root=FOLDER]"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

parameter_block() {
    # Print the lines of the parameter block of this script.
    sed -n '/^# =* BEGIN RUN PARAMETERS/,/^# =* END RUN PARAMETERS/p' "${BASH_SOURCE[0]}" | sed '1d;$d'
}

# Names of the block, in order: every line that starts with name=.
mapfile -t parameter_names < <(parameter_block | sed -n 's/^\([A-Za-z_][A-Za-z0-9_]*\)=.*/\1/p')

run_name="${1:?$usage}"
shift
# The name becomes a folder name, a Slurm job name and part of a log file name.
if [[ ! "$run_name" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "RUN_NAME must start with a letter or digit and contain only letters, digits, dot, underscore and hyphen: $run_name" >&2
    exit 1
fi

resume=""
# Value of the block for every name set on the command line, and the names in the order given.
declare -A block_value
changed_names=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --resume) resume="yes"; shift ;;
        --set)
            assignment="${2:?$usage}"; shift 2
            name="${assignment%%=*}"; value="${assignment#*=}"
            if [ "$name" = "$assignment" ] || [[ ! " ${parameter_names[*]} " == *" $name "* ]]; then
                echo "--set needs name=value with a name of the parameter block, got: $assignment" >&2
                exit 1
            fi
            if [[ ! "$value" =~ ^[A-Za-z0-9_.,/+:-]+$ ]]; then
                echo "the value of $name may hold only letters, digits and the characters _ . , / + : -, got: $value" >&2
                exit 1
            fi
            if [ -z "${block_value[$name]+set}" ]; then
                block_value[$name]="${!name}"
                changed_names+=("$name")
            fi
            printf -v "$name" '%s' "$value"
            ;;
        *) echo "unknown argument: $1. $usage" >&2; exit 1 ;;
    esac
done
# A resumed run keeps its parameters. Only the place of the run folder may be given again.
if [ -n "$resume" ]; then
    for name in "${changed_names[@]}"; do
        if [ "$name" != "runs_root" ]; then
            echo "--resume continues a run with the parameters it was submitted with: --set $name is not allowed" >&2
            exit 1
        fi
    done
fi
if [[ ! "$time_limit" =~ ^([0-9]+-)?[0-9]{1,2}(:[0-9]{2}){0,2}$ ]]; then
    echo "time_limit must look like 1-00:00:00 or 00:30:00, got: $time_limit" >&2
    exit 1
fi
# The jobs and the tools below run in other folders: make the place of the runs absolute.
case "$runs_root" in
    /*) ;;
    *) runs_root="$PWD/$runs_root" ;;
esac

# The jobs inherit the environment of this shell. Refuse to submit if one of
# sbatch's own input variables (SBATCH_PARTITION and so on) is set.
for variable in $(compgen -v SBATCH_ || true); do
    echo "$variable is set in this shell (value: '${!variable}'). Unset it before submitting" >&2
    exit 1
done

run_folder="$runs_root/$run_name"
log_folder="$run_folder/logs"
record="$run_folder/output/run_parameters.txt"

solver_tool() {
    # Run a standard library module of the code copy of this run (python -m solver.NAME ...).
    # Input: $1 module name (regimes or params), then its arguments. Output: that of the module.
    local module="$1"
    shift
    (cd "$run_folder/code" && PYTHONDONTWRITEBYTECODE=1 python3 -m "solver.$module" "$@")
}

if [ -n "$resume" ]; then
    if [ ! -f "$record" ]; then
        echo "nothing to resume: $record does not exist" >&2
        exit 1
    fi
    # Two jobs must never train the same regime at once: refuse while a job of this run is alive.
    alive_jobs="$(squeue --noheader --user="$USER" --format='%i %j' | awk -v prefix="${run_name}_" 'index($2, prefix) == 1')"
    if [ -n "$alive_jobs" ]; then
        echo "jobs of run $run_name are still queued or running (job id, name):" >&2
        echo "$alive_jobs" >&2
        echo "wait for them or cancel them, then resume" >&2
        exit 1
    fi
else
    mkdir -p "$runs_root"
    # mkdir without -p fails if the folder exists, so two submissions cannot share a name.
    if ! mkdir "$run_folder" 2> /dev/null; then
        echo "run folder $run_folder already exists (or cannot be created). Choose another RUN_NAME, or use --resume" >&2
        exit 1
    fi
    mkdir "$run_folder/code" "$log_folder" "$run_folder/output"
fi

declare -A job_id_of_regime
# If a step below fails, say what is already there.
trap 'status=$?
      if [ "$status" -ne 0 ]; then
          echo "submission failed. Run folder: $run_folder" >&2
          if [ -z "$resume" ]; then echo "remove it before using the name again: rm -r \"$run_folder\"" >&2; fi
          if [ "${#job_id_of_regime[@]}" -gt 0 ]; then echo "cancel the queued jobs with: scancel ${job_id_of_regime[*]}" >&2; fi
      fi' EXIT

if [ -z "$resume" ]; then
    # Copy the code the jobs will run, and record which state of the repository it is.
    cp -r "$REPO_ROOT/solver" "$REPO_ROOT/scripts" "$run_folder/code/"
    find "$run_folder/code" -name __pycache__ -prune -exec rm -r {} +
    {
        echo "repository $REPO_ROOT"
        echo "commit $(git -C "$REPO_ROOT" rev-parse HEAD) on branch $(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD)"
        echo "files that differ from that commit (git status --short):"
        git -C "$REPO_ROOT" status --short
    } > "$run_folder/code/GIT_STATE.txt"
    git -C "$REPO_ROOT" diff HEAD -- solver scripts > "$run_folder/code/uncommitted.diff"

    # Two values are fixed here, so that the record states what the run really uses.
    if [ "$seed" = "random" ]; then
        seed=$(( $(od -An -N4 -tu4 /dev/urandom) % 2147483647 ))
    fi
    case "$pretrained_folder" in
        /*) ;;
        *) pretrained_folder="$REPO_ROOT/$pretrained_folder" ;;
    esac

    # Write the block with the values of this run: comment lines as they are,
    # every parameter line with its current value and its comment.
    {
        echo "# Parameters of run $run_name, written by scripts/submit_run.sh on $(date '+%Y-%m-%d %H:%M:%S')."
        if [ "${#changed_names[@]}" -gt 0 ]; then
            for name in "${changed_names[@]}"; do
                echo "# Set on the command line: $name=${!name} (block value ${block_value[$name]})"
            done
        else
            echo "# No value was set on the command line."
        fi
        while IFS= read -r line; do
            if [[ "$line" =~ ^([A-Za-z_][A-Za-z0-9_]*)=[^#]*(#.*)?$ ]]; then
                name="${BASH_REMATCH[1]}"; comment="${BASH_REMATCH[2]}"
                printf '%s=%s%s\n' "$name" "${!name}" "${comment:+   $comment}"
            else
                printf '%s\n' "$line"
            fi
        done < <(parameter_block)
    } > "$record"
    printf 'job\tjob_id\tdepends_on\n' > "$log_folder/job_ids.tsv"
fi

# Names, kinds and consistency of the recorded parameters. A failure stops the submission.
solver_tool params check "$run_folder"
# From here on every value is taken from the record, read by the reader the programs use.
recorded_pi="$(solver_tool params value "$run_folder" pi)"
recorded_time_limit="$(solver_tool params value "$run_folder" time_limit)"
recorded_cpus="$(solver_tool params value "$run_folder" cpus_per_task)"
recorded_pretrained_folder="$(solver_tool params value "$run_folder" pretrained_folder)"
if [ ! -d "$recorded_pretrained_folder" ]; then
    echo "warm start weights are missing: $recorded_pretrained_folder" >&2
    exit 1
fi

submit_job() {
    # Submit one job of this run and print its job id.
    #
    # Inputs: $1 job name suffix, $2 dependency job ids separated by ":" (may
    #         be empty), $3 sbatch file in the code copy, $4 time limit and
    #         $5 number of CPUs (empty: those in the sbatch file), then
    #         VARIABLE=value pairs for the environment of the job.
    # Output: the Slurm job id on stdout.
    local name="$1" dependency_ids="$2" sbatch_file="$3" job_time_limit="$4" job_cpus="$5"
    shift 5
    local dependency_options=() resource_options=()
    if [ -n "$dependency_ids" ]; then
        dependency_options=(--dependency="afterok:$dependency_ids" --kill-on-invalid-dep=yes)
    fi
    if [ -n "$job_time_limit" ]; then
        resource_options+=(--time="$job_time_limit")
    fi
    if [ -n "$job_cpus" ]; then
        resource_options+=(--cpus-per-task="$job_cpus")
    fi
    # The job variables travel in the environment of sbatch. TMPDIR of the
    # login shell must not leak into the job (Slurm sets its own).
    env -u TMPDIR RUN_FOLDER="$run_folder" "$@" \
        sbatch --parsable \
        --job-name="${run_name}_${name}" \
        --output="$log_folder/${name}_%j.out" \
        "${dependency_options[@]}" "${resource_options[@]}" \
        --export=ALL \
        "$run_folder/code/scripts/$sbatch_file"
}

# The order and the dependencies are read into variables first: a failure of the tool stops the script here.
solve_order="$(solver_tool regimes order)"
for regime in $solve_order; do
    if [ -f "$run_folder/output/$regime/weights_best.npz" ]; then
        echo "$regime is already trained, skipped"
        continue
    fi
    # Translate the regimes this one waits for into their Slurm job ids (trained regimes have none).
    regime_dependencies="$(solver_tool regimes dependencies "$regime" "$recorded_pi")"
    dependency_ids=""
    for dependency in $regime_dependencies; do
        if [ -n "${job_id_of_regime[$dependency]:-}" ]; then
            dependency_ids="${dependency_ids:+$dependency_ids:}${job_id_of_regime[$dependency]}"
        elif [ ! -f "$run_folder/output/$dependency/weights_best.npz" ]; then
            echo "$regime needs $dependency, which is neither trained nor submitted" >&2
            exit 1
        fi
    done
    job_id=$(submit_job "$regime" "$dependency_ids" train_regime.sbatch "$recorded_time_limit" "$recorded_cpus" REGIME="$regime")
    job_id_of_regime[$regime]="$job_id"
    printf '%s\t%s\t%s\n' "$regime" "$job_id" "${dependency_ids:-none}" | tee -a "$log_folder/job_ids.tsv"
done

# The simulation needs every regime: it waits for all training jobs of this submission.
all_job_ids="$(IFS=:; echo "${job_id_of_regime[*]}")"
simulation_job_id=$(submit_job deterministic_simulation "$all_job_ids" simulate_deterministic.sbatch "" "")
printf '%s\t%s\t%s\n' deterministic_simulation "$simulation_job_id" "${all_job_ids:-none}" | tee -a "$log_folder/job_ids.tsv"
echo "run folder: $run_folder"
echo "parameters: $record"
