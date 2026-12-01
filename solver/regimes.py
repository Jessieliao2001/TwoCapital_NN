"""The six HJB regimes as records, and the order in which they are solved.

A regime is a damage state (before or after the damage jump) and a technology
state (green productivity A_g, A_g(l') or A_g(l'') in the paper, here "pre",
"interm" and "post"). The equations of the six regimes differ in five places
only, and each record states them:

1. the green productivity in consumption (field A_g),
2. the slope of log N in Y (field damage),
3. the R&D block: control i_r, the log R terms and its first order condition (field has_rd),
4. the jump terms (field jumps),
5. the columns of the network input (field inputs).

This module holds data and lookups only and imports only the standard library,
so the submit script can call it on the login node.

Command line:
    python -m solver.regimes order
    python -m solver.regimes dependencies REGIME PI
    python -m solver.regimes describe REGIME
"""
import sys
from dataclasses import dataclass

# Names of the sampled state columns, in the order in which every function takes them.
STATE_COLUMNS = ("logK", "Z", "Y", "logR", "lambda_3", "log_xi")


@dataclass(frozen=True)
class Jump:
    """One jump out of a regime, as it enters the HJB right side.

    Attributes
    ----------
    event : str
        "technology" or "damage".
    target : str
        Regime after the jump. Its trained value network gives the continuation value.
    share : str
        Technology jumps only: the factor of R / varrho in the arrival rate, one of
        "pi", "one_minus_pi" and "one". A damage jump has arrival rate J_d(Y), split
        equally over the L realizations lambda_3(l), and its target is evaluated at
        Y = y_upper and lambda_3 = lambda_3(l).
    """
    event: str
    target: str
    share: str = "one"


@dataclass(frozen=True)
class RegimeSpec:
    """Everything that distinguishes one of the six HJB regimes.

    Attributes
    ----------
    name : str
        Regime name, also the name of its output folder.
    damage : str
        "pre" or "post" the damage jump. Post damage, log N has the extra slope lambda_3 (Y - y_upper).
    tech : str
        "pre", "interm" or "post".
    A_g : str
        Parameter name of the green productivity in consumption.
    has_rd : bool
        True if the regime has the R&D control i_r, the log R terms and the first order condition of i_r.
    inputs : tuple of str
        Columns of the network input, in order. A name that is not a state column is a
        parameter name and gives a constant column.
    jumps : tuple of Jump
        Jumps in the order in which they are added to the HJB right side.
    legacy_folder : str
        Folder of the warm start weights inside the pretrained folder.
    """
    name: str
    damage: str
    tech: str
    A_g: str
    has_rd: bool
    inputs: tuple
    jumps: tuple
    legacy_folder: str

    @property
    def control_networks(self):
        """Names of the control networks, in the order of the control optimizer (i_g, i_d, i_r)."""
        return ("i_g_nn", "i_d_nn") + (("i_r_nn",) if self.has_rd else ())

    @property
    def networks(self):
        """Names of all trained networks of the regime, the value network first."""
        return ("v_nn",) + self.control_networks

    @property
    def width(self):
        """Number of columns of the network input."""
        return len(self.inputs)

    @property
    def residual_names(self):
        """Names of the validation residuals, in the order of the columns of training_history.csv."""
        return ("loss_v", "loss_FOC_d", "loss_FOC_g") + (("loss_FOC_r",) if self.has_rd else ()) + ("loss_dv_dY",)


# The network input repeats log xi three times with R&D and twice without. The
# warm start weights have these widths, so the layout is kept.
LOG_XI_WITH_RD = ("log_xi", "log_xi", "log_xi")
LOG_XI_NO_RD = ("log_xi", "log_xi")

REGIMES = {spec.name: spec for spec in (
    RegimeSpec(name="PostDamagePostTech", damage="post", tech="post", A_g="A_g_prime_prime", has_rd=False,
               inputs=("logK", "Z", "Y", "lambda_3", "A_g_prime_prime") + LOG_XI_NO_RD,
               jumps=(),
               legacy_folder="post_tech_post_damage"),
    RegimeSpec(name="PostDamageIntermTech", damage="post", tech="interm", A_g="A_g_prime", has_rd=True,
               inputs=("logK", "Z", "Y", "logR", "lambda_3") + LOG_XI_WITH_RD,
               jumps=(Jump("technology", "PostDamagePostTech", "one"),),
               legacy_folder="pre_tech_post_damage"),
    RegimeSpec(name="PostDamagePreTech", damage="post", tech="pre", A_g="A_g", has_rd=True,
               inputs=("logK", "Z", "Y", "logR", "lambda_3") + LOG_XI_WITH_RD,
               jumps=(Jump("technology", "PostDamagePostTech", "pi"),
                      Jump("technology", "PostDamageIntermTech", "one_minus_pi")),
               legacy_folder="pre_tech_post_damage"),
    RegimeSpec(name="PreDamagePostTech", damage="pre", tech="post", A_g="A_g_prime_prime", has_rd=False,
               inputs=("logK", "Z", "Y", "A_g_prime_prime") + LOG_XI_NO_RD,
               jumps=(Jump("damage", "PostDamagePostTech"),),
               legacy_folder="post_tech_pre_damage"),
    RegimeSpec(name="PreDamageIntermTech", damage="pre", tech="interm", A_g="A_g_prime", has_rd=True,
               inputs=("logK", "Z", "Y", "logR") + LOG_XI_WITH_RD,
               jumps=(Jump("technology", "PreDamagePostTech", "one"),
                      Jump("damage", "PostDamageIntermTech")),
               legacy_folder="pre_tech_pre_damage"),
    RegimeSpec(name="PreDamagePreTech", damage="pre", tech="pre", A_g="A_g", has_rd=True,
               inputs=("logK", "Z", "Y", "logR") + LOG_XI_WITH_RD,
               jumps=(Jump("technology", "PreDamagePostTech", "pi"),
                      Jump("technology", "PreDamageIntermTech", "one_minus_pi"),
                      Jump("damage", "PostDamagePreTech")),
               legacy_folder="pre_tech_pre_damage"),
)}

# Each regime is listed after every regime whose value network it loads.
SOLVE_ORDER = ("PostDamagePostTech", "PostDamageIntermTech", "PreDamagePostTech",
               "PostDamagePreTech", "PreDamageIntermTech", "PreDamagePreTech")


def active_jumps(spec, pi):
    """Return the jumps of a regime that are part of its HJB for a given pi.

    Parameters
    ----------
    spec : RegimeSpec
        Regime record.
    pi : float
        Probability that the first technology jump goes straight to A_g(l'').

    Returns
    -------
    tuple of Jump
        The jumps of spec in their order, without the jump of share 1 - pi when pi is one.
    """
    return tuple(jump for jump in spec.jumps if not (jump.share == "one_minus_pi" and pi >= 1.0))


def dependencies(name, pi):
    """Return the regimes whose trained value networks a regime loads.

    Parameters
    ----------
    name : str
        Regime name.
    pi : float
        See active_jumps.

    Returns
    -------
    tuple of str
        Target regimes of the active jumps, in order, without repetition.
    """
    targets = []
    for jump in active_jumps(REGIMES[name], pi):
        if jump.target not in targets:
            targets.append(jump.target)
    return tuple(targets)


def validate_regimes():
    """Check the records against the rules that generate them. Raises ValueError on a violation.

    The rules: R&D exactly before the last technology jump, the input layout, the
    productivity of each technology state, technology jumps within a damage state,
    damage jumps within a technology state, and a solve order that respects the
    dependencies. Runs when the module is imported.
    """
    productivity = {"pre": "A_g", "interm": "A_g_prime", "post": "A_g_prime_prime"}
    technology_shares = {"pre": {"interm": "one_minus_pi", "post": "pi"}, "interm": {"post": "one"}, "post": {}}

    def require(condition, message):
        """Raise ValueError with the message if the condition fails."""
        if not condition:
            raise ValueError(message)

    for spec in REGIMES.values():
        require(spec.has_rd == (spec.tech != "post"), f"{spec.name}: R&D flag does not match the technology state")
        require(spec.A_g == productivity[spec.tech], f"{spec.name}: wrong green productivity")
        expected_inputs = (("logK", "Z", "Y") + (("logR",) if spec.has_rd else ())
                           + (("lambda_3",) if spec.damage == "post" else ())
                           + (("A_g_prime_prime",) if spec.tech == "post" else ())
                           + (LOG_XI_WITH_RD if spec.has_rd else LOG_XI_NO_RD))
        require(spec.inputs == expected_inputs, f"{spec.name}: input layout {spec.inputs} breaks the layout rule")
        for jump in spec.jumps:
            require(jump.target in REGIMES, f"{spec.name}: unknown jump target {jump.target}")
            target = REGIMES[jump.target]
            if jump.event == "technology":
                require(target.damage == spec.damage and technology_shares[spec.tech].get(target.tech) == jump.share,
                        f"{spec.name}: technology jump to {jump.target} breaks the rule")
            else:
                require(jump.event == "damage" and spec.damage == "pre" and target.damage == "post"
                        and target.tech == spec.tech, f"{spec.name}: damage jump to {jump.target} breaks the rule")
        require(len(spec.jumps) == len(technology_shares[spec.tech]) + (spec.damage == "pre"),
                f"{spec.name}: wrong number of jumps")
    require(set(SOLVE_ORDER) == set(REGIMES) and len(SOLVE_ORDER) == len(REGIMES),
            "SOLVE_ORDER must list every regime once")
    for position, name in enumerate(SOLVE_ORDER):
        require(all(jump.target in SOLVE_ORDER[:position] for jump in REGIMES[name].jumps),
                f"{name} is solved before a regime it can jump to")


def describe_regime(name):
    """Return a short text that spells out the HJB pieces of one regime.

    Parameters
    ----------
    name : str
        Regime name.

    Returns
    -------
    str
        Several lines: damage slope, consumption, inputs, R&D block, jumps, networks.
    """
    spec = REGIMES[name]
    slope = "lambda_1 + lambda_2 Y" + (" + lambda_3 (Y - y_upper)" if spec.damage == "post" else "")
    curvature = "lambda_2" + (" + lambda_3" if spec.damage == "post" else "")
    rates = {"pi": "s pi R / varrho", "one_minus_pi": "s (1 - pi) R / varrho (dropped when pi = 1)",
             "one": "s R / varrho"}
    lines = [spec.name,
             f"  damage {spec.damage}:  d log N / dY = {slope},  second derivative {curvature}",
             f"  consumption:  c = (A_d - i_d)(1 - Z) + ({spec.A_g} - i_g) Z" + (" - i_r" if spec.has_rd else ""),
             f"  inputs ({spec.width}):   {', '.join(spec.inputs)}",
             "  R&D block:    " + ("yes (v_logR, v_logRlogR, h_r, FOC_r)" if spec.has_rd else "no"),
             "  jumps, in the order in which they are added:" + ("" if spec.jumps else " none")]
    for jump in spec.jumps:
        if jump.event == "technology":
            lines.append(f"    technology -> {jump.target}: rate {rates[jump.share]}, same state")
        else:
            lines.append(f"    damage     -> {jump.target}: rate J_d(Y) / L per lambda_3(l), at Y = y_upper")
    lines.append(f"  networks:     {', '.join(spec.networks)}, warm start folder {spec.legacy_folder}")
    lines.append(f"  history:      step,{','.join(spec.residual_names)},elapsed_time")
    return "\n".join(lines)


validate_regimes()


if __name__ == "__main__":
    usage = "usage: python -m solver.regimes order | dependencies REGIME PI | describe REGIME"
    arguments = sys.argv[1:]
    if arguments == ["order"]:
        print(" ".join(SOLVE_ORDER))
    elif len(arguments) == 3 and arguments[0] == "dependencies" and arguments[1] in REGIMES:
        # PI is the value of the parameter pi as python -m solver.params value prints it.
        print(" ".join(dependencies(arguments[1], float(arguments[2]))))
    elif len(arguments) == 2 and arguments[0] == "describe" and arguments[1] in REGIMES:
        print(describe_regime(arguments[1]))
    else:
        sys.exit(usage)
