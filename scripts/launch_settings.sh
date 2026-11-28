#!/bin/bash
# Launch settings of the benchmark run: six HJB regimes, two stage technology jump.
#
# Sourced by submit_run.sh, train_regime.sbatch and simulate_deterministic.sbatch.
# The values are those of Haoyang Sun's launcher (parallel_handle.sbatch at
# commit 1161a31), whose last assignment of the control learning rate in the
# regimes with R&D is 4e-5. The README of that commit names 1e-3 instead. Mike
# Barnett chose 4e-5 on 2026-11-25 after comparing both. Nothing here changes
# a model equation or a model parameter: those live in models/.

# Folder under which every run gets its own folder RUN_TAG (code copy, output, logs).
RUNS_ROOT="${RUNS_ROOT:-/project/lhansen/TwoCapital_DL/runs}"

# Environment variables that the model code reads (models/params.py and the
# main block of each regime file), plus MODEL_SEED, which earlier launchers
# set. A value set in the submitting shell would silently change a run, so
# submit_run.sh refuses to submit if one is set.
MODEL_OVERRIDE_VARIABLES=(
    MODEL_SIGMA_D MODEL_SIGMA_G MODEL_GAMMA_D MODEL_GAMMA_G MODEL_THETA_D
    MODEL_THETA_G MODEL_PSI0 MODEL_SEED LOGXI_MIN LOGXI_MAX
    VALIDATION_BATCH_SIZE VALIDATION_BATCHES VALIDATION_CONTROL_WEIGHT
    GRADIENT_CLIP_NORM ENABLE_TENSORBOARD
)

# The six HJB regimes in an order that respects the continuation values:
# a regime is listed after every regime whose trained value network it loads.
REGIMES_IN_SOLVE_ORDER=(
    PostDamagePostTech
    PostDamageIntermTech
    PreDamagePostTech
    PostDamagePreTech
    PreDamageIntermTech
    PreDamagePreTech
)

# Settings of the deterministic simulation (no realized jumps, no Brownian
# draws). 148.6 stands for the case without robustness concerns.
DEFAULT_SIMULATION_XIS="0.05,0.1,0.3,148.6"
DEFAULT_SIMULATION_Y0="1.2"
DEFAULT_SIMULATION_T="60"
DEFAULT_SIMULATION_DT="0.08333333333333333"

regime_dependencies() {
    # Print the regimes whose trained value networks the given regime loads.
    #
    # Input:  $1 regime name, one of REGIMES_IN_SOLVE_ORDER.
    # Output: space separated regime names on stdout (empty for the terminal regime).
    case "$1" in
        PostDamagePostTech)   echo "" ;;
        PostDamageIntermTech) echo "PostDamagePostTech" ;;
        PreDamagePostTech)    echo "PostDamagePostTech" ;;
        PostDamagePreTech)    echo "PostDamagePostTech PostDamageIntermTech" ;;
        PreDamageIntermTech)  echo "PreDamagePostTech PostDamageIntermTech" ;;
        PreDamagePreTech)     echo "PreDamagePostTech PreDamageIntermTech PostDamagePreTech" ;;
        *) echo "unknown regime: $1" >&2; return 1 ;;
    esac
}

set_launch_settings() {
    # Set the launch variables of one regime.
    #
    # Input:  $1 regime name. Optional environment variables, set by submit_run.sh
    #         for the jobs of one run: NUM_ITERATIONS_OVERRIDE, LOGGING_FREQUENCY_OVERRIDE
    #         and CONTROL_LEARNING_RATE_WITH_RD_OVERRIDE (empty or unset: the defaults below).
    # Output: the shell variables batch_size, num_iterations, pretrained_folder,
    #         logging_frequency, learning_rates, hidden_layer_activations,
    #         output_layer_activations, num_hidden_layers, num_neurons,
    #         learning_rate_schedule_type and foldername. They are the twelve
    #         command line arguments of models/<Regime>.py after the export folder.
    local regime="$1"
    regime_dependencies "$regime" > /dev/null || return 1

    batch_size="128"
    num_neurons="32"
    num_hidden_layers="4"
    num_iterations="1000000"
    logging_frequency="1000"
    # "None": start from the four regime warm start in pretrained/nber_legacy.
    pretrained_folder="None"
    # Order: value network, green investment, dirty investment, R&D.
    hidden_layer_activations="swish,tanh,tanh,softplus"
    output_layer_activations="softplus,custom,custom,softplus"
    learning_rate_schedule_type="warmup_cosine"

    # Optional overrides, used only for a short test of the whole chain.
    num_iterations="${NUM_ITERATIONS_OVERRIDE:-$num_iterations}"
    logging_frequency="${LOGGING_FREQUENCY_OVERRIDE:-$logging_frequency}"

    # Learning rates: value network, then the control networks. The control rate of the four
    # regimes with R&D can be replaced for one run (submit_run.sh --control-learning-rate), to
    # check that a result does not depend on it.
    local control_learning_rate_with_rd="${CONTROL_LEARNING_RATE_WITH_RD_OVERRIDE:-40e-6}"
    local learning_rates_with_rd="10e-6,${control_learning_rate_with_rd}"
    case "$regime" in
        # The two post technology regimes have no R&D control.
        PostDamagePostTech|PreDamagePostTech) learning_rates="10e-6,40e-4" ;;
        *)                                    learning_rates="$learning_rates_with_rd" ;;
    esac

    # Twelfth argument of the regime scripts. They read it but never use it.
    foldername="TwoStageTech_LR_${learning_rate_schedule_type}_${learning_rates_with_rd}_${batch_size}_neurons_${num_neurons}_#HiddenLayer_${num_hidden_layers}_num_iterations${num_iterations}"
}
