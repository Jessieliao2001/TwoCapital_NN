"""The equations, written once for the six regimes.

Given a regime record, a set of parameters, a batch of states and the networks,
the functions here return the HJB right side and the residuals of the first
order conditions. The simulation uses the same functions for the controls, the
drifts, the distortions and the jump intensities.

The code solves for v = V + log N, where V is the value function of the paper
and N the damage function, so V_Y = v_Y - d log N / dY.

No precision is written here: constants take the precision of the state, so the
same code runs in single precision (training) and in double precision (checks).

Names used throughout: spec is a RegimeSpec, p a Params, state a State.
"""
from typing import NamedTuple, Optional

import torch
from torch import Tensor

from .regimes import REGIMES, STATE_COLUMNS, active_jumps


class State(NamedTuple):
    """A batch of states: six columns, each of shape (batch, 1)."""
    logK: Tensor
    Z: Tensor
    Y: Tensor
    logR: Tensor
    lambda_3: Tensor
    log_xi: Tensor


class Controls(NamedTuple):
    """Investment rates over capital. i_r is None in a regime without R&D."""
    i_g: Tensor
    i_d: Tensor
    i_r: Optional[Tensor]


class ValueDerivatives(NamedTuple):
    """Derivatives of v in the state. The log R entries are None in a regime without R&D."""
    v_logK: Tensor
    v_logKlogK: Tensor
    v_logKZ: Tensor
    v_Z: Tensor
    v_ZZ: Tensor
    v_Y: Tensor
    v_YY: Tensor
    v_logR: Optional[Tensor]
    v_logRlogR: Optional[Tensor]


class Distortions(NamedTuple):
    """Drift distortions of the four Brownian motions. h_r is None in a regime without R&D."""
    h_d: Tensor
    h_g: Tensor
    h_y: Tensor
    h_r: Optional[Tensor]


class HJBTerms(NamedTuple):
    """Result of pde_rhs. The HJB residual is rhs - delta_v."""
    rhs: Tensor                    # HJB right side without - delta v
    delta_v: Tensor                # delta v
    v_Y: Tensor                    # derivative of v in Y
    c: Tensor                      # consumption over capital, not floored
    one_plus_theta_g_i_g: Tensor   # 1 + theta_g i_g, not floored
    one_plus_theta_d_i_d: Tensor   # 1 + theta_d i_d, not floored
    FOC_d: Tensor                  # residual of the first order condition of i_d
    FOC_g: Tensor                  # residual of the first order condition of i_g
    FOC_r: Optional[Tensor]        # residual of the first order condition of i_r, with R&D only
    v_logR: Optional[Tensor]       # derivative of v in log R, with R&D only


assert State._fields == STATE_COLUMNS


def sample_state(p, batch_size, generator, dtype=torch.float32):
    """Sample a batch of states, each column stratified and shuffled on its own.

    The range of a column is cut into batch_size equal cells, one uniform draw is
    taken in each cell, and the draws of the column are shuffled.

    Parameters
    ----------
    p : Params
        Gives the sampling ranges.
    batch_size : int
    generator : torch.Generator
        Source of every random draw, so that a run can be repeated from its seed.
    dtype : torch.dtype
        Precision of the returned columns. The draws are made in single precision.

    Returns
    -------
    State
    """
    columns = []
    for name in STATE_COLUMNS:
        lower, upper = getattr(p, name + "_min"), getattr(p, name + "_max")
        edges = torch.linspace(lower, upper, batch_size + 1, dtype=torch.float32)
        offsets = torch.rand((batch_size, 1), generator=generator, dtype=torch.float32)
        draws = edges[:-1].reshape(-1, 1) + (edges[1:] - edges[:-1]).reshape(-1, 1) * offsets
        columns.append(draws[torch.randperm(batch_size, generator=generator)].to(dtype))
    return State(*columns)


def network_input(columns, state, p, after_jump=None):
    """Concatenate the named columns into a network input.

    Parameters
    ----------
    columns : tuple of str
        The inputs field of a regime record.
    state : State
    p : Params
        A column name that is not a state column is a parameter and gives a constant column.
    after_jump : dict, optional
        Column name -> value the state takes right after a jump, for example
        {"Y": 2.5, "lambda_3": 0.25}.

    Returns
    -------
    Tensor
        Shape (batch, len(columns)), in the precision of the state.
    """
    after_jump = after_jump or {}

    def column(name):
        """Return one input column: value after the jump, state column or parameter constant."""
        if name in after_jump:
            return torch.full_like(state.Y, after_jump[name])
        if name in STATE_COLUMNS:
            return getattr(state, name)
        return torch.full_like(state.Y, getattr(p, name))

    return torch.cat([column(name) for name in columns], dim=1)


def controls_from_networks(spec, networks, X):
    """Evaluate the control networks of a regime at a network input.

    Parameters
    ----------
    networks : mapping
        Network name (i_g_nn, i_d_nn and, with R&D, i_r_nn) -> network.
    X : Tensor
        From network_input with the inputs of the regime.

    Returns
    -------
    Controls
        The R&D network gives -log i_r, so i_r = exp(-network) lies in (0, 1).
    """
    i_r = torch.exp(-networks["i_r_nn"](X)) if spec.has_rd else None
    return Controls(networks["i_g_nn"](X), networks["i_d_nn"](X), i_r)


def value_and_controls(spec, p, networks, state):
    """Evaluate the networks of a regime at a batch of states.

    Parameters
    ----------
    networks : mapping
        Network name (v_nn, i_g_nn, i_d_nn and, with R&D, i_r_nn) -> network.

    Returns
    -------
    v : Tensor
        Value, shape (batch, 1).
    controls : Controls
    """
    X = network_input(spec.inputs, state, p)
    return networks["v_nn"](X), controls_from_networks(spec, networks, X)


def value_with_derivatives(spec, value_network, X):
    """Value v and its first and second derivatives in log K, Z, Y and, with R&D, log R.

    The derivatives are carried through the layers of the network together with the
    value, in one forward pass (FeedForwardSubNet.forward_with_derivatives). Each state
    variable is one column of the network input, so a derivative in the state is a
    derivative in that column.

    Parameters
    ----------
    value_network : FeedForwardSubNet
    X : Tensor
        From network_input with the inputs of the regime.

    Returns
    -------
    v : Tensor
        Shape (batch, 1).
    derivatives : ValueDerivatives
        They depend on the weights of the network like v does, so a loss built from them
        can be differentiated with respect to the weights.
    """
    names = ("logK", "Z", "Y") + (("logR",) if spec.has_rd else ())
    columns = tuple(spec.inputs.index(name) for name in names)
    # Second derivatives needed: (log K, log K), (log K, Z), (Z, Z), (Y, Y) and, with R&D, (log R, log R).
    pairs = ((0, 0), (0, 1), (1, 1), (2, 2)) + (((3, 3),) if spec.has_rd else ())
    v, first, second = value_network.forward_with_derivatives(X, columns, pairs)
    v_logR, v_logRlogR = (first[3], second[4]) if spec.has_rd else (None, None)
    return v, ValueDerivatives(first[0], second[0], second[1], first[1], second[2], first[2], second[3],
                               v_logR, v_logRlogR)


def log_N_slopes(damage, Y, lambda_3, p):
    """First and second derivative of log N in Y, so that V_Y = v_Y - n_Y and V_YY = v_YY - n_YY.

    Before the damage jump n_Y = lambda_1 + lambda_2 Y and n_YY = lambda_2. After it,
    with Y the shifted temperature, n_Y = lambda_1 + lambda_2 Y + lambda_3 (Y - y_upper)
    and n_YY = lambda_2 + lambda_3, for every Y of the sample.

    Parameters
    ----------
    damage : str
        "pre" or "post", the damage field of the regime record.
    Y, lambda_3 : Tensor
        State columns.
    p : Params

    Returns
    -------
    n_Y, n_YY : Tensor or float
        n_YY is a number before the damage jump and a tensor after it.
    """
    if damage == "post":
        return p.lambda_1 + p.lambda_2 * Y + lambda_3 * (Y - p.y_upper), p.lambda_2 + lambda_3
    return p.lambda_1 + p.lambda_2 * Y, p.lambda_2


def emissions(p, state):
    """Emissions E = eta A_d (1 - Z) K, a tensor of the shape of the state columns."""
    return p.eta * p.A_d * (1 - state.Z) * torch.exp(state.logK)


def consumption(spec, p, state, controls):
    """Consumption over capital, c = (A_d - i_d)(1 - Z) + (A_g - i_g) Z - i_r.

    A_g is the green productivity of the technology state of the regime (spec.A_g). The
    last term is absent in a regime without R&D.

    Returns
    -------
    Tensor
        c, not floored.
    """
    c = (p.A_d - controls.i_d) * (1 - state.Z) + (getattr(p, spec.A_g) - controls.i_g) * state.Z
    return c - controls.i_r if spec.has_rd else c


def distortions(spec, p, state, derivatives):
    """Drift distortions of the four Brownian motions.

    h_d = -(v_logK - Z v_Z)(1 - Z) sigma_d / xi, h_g = -(v_logK + (1 - Z) v_Z) Z sigma_g / xi,
    h_y = -(v_Y - n_Y) varsigma E / xi with the slope n_Y of the damage state of the regime,
    and, with R&D, h_r = -v_logR sigma_r / xi.

    Parameters
    ----------
    derivatives : ValueDerivatives
        Derivatives of v at state.

    Returns
    -------
    Distortions
    """
    Z, xi, d = state.Z, torch.exp(state.log_xi), derivatives
    n_Y, _ = log_N_slopes(spec.damage, state.Y, state.lambda_3, p)
    h_d = -1.0 / xi * ((d.v_logK - Z * d.v_Z) * (1 - Z) * p.sigma_d)
    h_g = -1.0 / xi * ((d.v_logK + (1 - Z) * d.v_Z) * Z * p.sigma_g)
    h_y = -1.0 / xi * (d.v_Y - n_Y) * emissions(p, state) * p.varsigma
    h_r = -1.0 / xi * d.v_logR * p.sigma_r if spec.has_rd else None
    return Distortions(h_d, h_g, h_y, h_r)


def floored(x, p):
    """Return the tensor x floored at p.log_argument_floor, the smallest logarithm argument or divisor."""
    return torch.clamp(x, min=p.log_argument_floor)


def investment_arguments(p, controls):
    """Return (1 + theta_d i_d, 1 + theta_g i_g), the arguments of the logarithms in capital growth, not floored."""
    return 1.0 + p.theta_d * controls.i_d, 1.0 + p.theta_g * controls.i_g


def log_capital_variance(p, Z):
    """Variance rate of log K, sigma_d^2 (1 - Z)^2 + sigma_g^2 Z^2, a tensor of the shape of Z."""
    return p.sigma_d**2 * (1 - Z)**2 + p.sigma_g**2 * Z**2


def knowledge_ratio_power(p, state, controls):
    """Return (i_r K / R)^psi_1, which enters the drift of log R and the first order condition of i_r."""
    return torch.exp(p.psi_1 * (torch.log(controls.i_r) + state.logK - state.logR))


def state_drifts(spec, p, state, controls, h=None):
    """Drifts of log K, Z, Y and log R.

    Parameters
    ----------
    h : Distortions, optional
        If given, the drifts under the distorted measure, which are the coefficients of
        the first derivatives of v in the HJB. If omitted, the drifts under the baseline
        measure, which the deterministic simulation follows.

    Returns
    -------
    tuple of Tensor
        (drift of log K, drift of Z, drift of Y, drift of log R). The last is None
        in a regime without R&D. The arguments of the logarithms are floored at
        p.log_argument_floor.
    """
    Z = state.Z
    one_plus_theta_d_i_d, one_plus_theta_g_i_g = investment_arguments(p, controls)
    growth_d = p.alpha_d + p.Gamma_d * torch.log(floored(one_plus_theta_d_i_d, p))
    growth_g = p.alpha_g + p.Gamma_g * torch.log(floored(one_plus_theta_g_i_g, p))
    # The Ito correction of the drift of log K is minus half its variance rate.
    drift_logK = growth_d * (1 - Z) + growth_g * Z - log_capital_variance(p, Z) / 2.0
    drift_Z = (growth_g - growth_d - Z * p.sigma_g**2 + (1 - Z) * p.sigma_d**2) * Z * (1 - Z)
    climate_sensitivity = p.theta_bar if h is None else p.theta_bar + h.h_y * p.varsigma
    drift_Y = climate_sensitivity * emissions(p, state)
    drift_logR = None
    if spec.has_rd:
        # The Ito correction of dR = ... + R sigma_r dW in the drift of log R is -0.5 sigma_r^2.
        drift_logR = -p.zeta + p.psi_0 * knowledge_ratio_power(p, state, controls) - 0.5 * p.sigma_r**2
    if h is not None:
        drift_logK = drift_logK + h.h_d * (1 - Z) * p.sigma_d + h.h_g * Z * p.sigma_g
        drift_Z = drift_Z + (h.h_g * p.sigma_g - h.h_d * p.sigma_d) * Z * (1 - Z)
        if spec.has_rd:
            drift_logR = drift_logR + p.sigma_r * h.h_r
    return drift_logK, drift_Z, drift_Y, drift_logR


def damage_intensity(Y, p):
    """Arrival rate of the damage jump, r_1 (exp(r_2 / 2 (Y - y_lower)^2) - 1) for Y above y_lower, else zero.

    Parameters
    ----------
    Y : Tensor
    p : Params

    Returns
    -------
    Tensor
        Shape of Y.
    """
    return p.r_1 * (torch.exp(p.r_2 / 2 * torch.pow(Y - p.y_lower, 2)) - 1) * (Y > p.y_lower).to(Y.dtype)


def technology_intensity(share, logR, p):
    """Arrival rate s · share · R / varrho of a technology jump, with s = p.tech_jump_intensity_scale.

    Parameters
    ----------
    share : str
        The share field of the jump: "pi", "one_minus_pi" or "one".
    logR : Tensor
    p : Params

    Returns
    -------
    Tensor
        Shape of logR.
    """
    factor = {"pi": p.pi, "one_minus_pi": 1 - p.pi, "one": 1.0}[share]
    return p.tech_jump_intensity_scale * factor * torch.exp(logR) / p.varrho


@torch.no_grad()
def evaluate_jump_targets(spec, p, continuation_networks, state):
    """Continuation values at the states right after each jump.

    They depend on no trained parameter of the regime, so they are computed once per
    batch without a graph and used in the value update and in the control update.

    Parameters
    ----------
    continuation_networks : mapping
        Regime name -> trained value network of that regime.

    Returns
    -------
    tuple
        One entry per active jump of spec, in order. A technology jump gives a tuple with
        one tensor (batch, 1): the state does not change. A damage jump gives a tuple of L
        tensors, one per lambda_3(l), each at Y = y_upper.
    """
    batch_size = state.Y.shape[0]
    values = []
    for jump in active_jumps(spec, p.pi):
        if jump.event == "damage":
            states_after_jump = [{"Y": p.y_upper, "lambda_3": lambda_3_l} for lambda_3_l in p.lambda_3_values]
        else:
            states_after_jump = [None]
        # All states after the jump go through the network as one batch.
        inputs = torch.cat([network_input(REGIMES[jump.target].inputs, state, p, after_jump)
                            for after_jump in states_after_jump])
        values.append(tuple(continuation_networks[jump.target](inputs).split(batch_size)))
    return tuple(values)


def jump_distortion(v_after, v, xi):
    """Distortion g = exp(-(v_after - v) / xi) of the intensity of a jump.

    Parameters
    ----------
    v_after, v : Tensor
        Value right after the jump and value before it.
    xi : Tensor

    Returns
    -------
    Tensor
        g, the factor by which the distorted intensity exceeds the baseline intensity.
    """
    return torch.exp(-1 / xi * (v_after - v))


def jump_terms(spec, p, jump_values, v, state):
    """Sum over the jumps of J g (v_after - v) + xi J (1 - g + g log g).

    Parameters
    ----------
    jump_values : tuple
        From evaluate_jump_targets on the same state.
    v : Tensor
        Value of the regime, shape (batch, 1).

    Returns
    -------
    Tensor
        Shape (batch, 1). Jumps are added in the order of the record. Each of the L
        realizations of a damage jump has intensity J_d / L.
    """
    xi = torch.exp(state.log_xi)
    total = torch.zeros_like(v)
    for jump, values_of_jump in zip(active_jumps(spec, p.pi), jump_values):
        if jump.event == "damage":
            J = damage_intensity(state.Y, p) / len(values_of_jump)
        else:
            J = technology_intensity(jump.share, state.logR, p)
        for v_after in values_of_jump:
            g = jump_distortion(v_after, v, xi)
            total = total + (J * g * (v_after - v) + xi * J * (1 - g + g * torch.log(g)))
    return total


def first_order_conditions(spec, p, state, controls, derivatives, c):
    """Residuals of the first order conditions of i_d, i_g and, with R&D, i_r.

    The common factors (1 - Z) and Z are divided out. Consumption and 1 + theta i are
    floored at p.log_argument_floor.

    Parameters
    ----------
    derivatives : ValueDerivatives
    c : Tensor
        Consumption over capital at state, from consumption.

    Returns
    -------
    tuple of Tensor
        (FOC_d, FOC_g, FOC_r). The last is None in a regime without R&D.
    """
    Z, d = state.Z, derivatives
    one_plus_theta_d_i_d, one_plus_theta_g_i_g = investment_arguments(p, controls)
    marginal_utility = p.delta / floored(c, p)
    FOC_d = -marginal_utility + p.Gamma_d * p.theta_d / floored(one_plus_theta_d_i_d, p) * (d.v_logK - Z * d.v_Z)
    FOC_g = (-marginal_utility
             + p.Gamma_g * p.theta_g / floored(one_plus_theta_g_i_g, p) * (d.v_logK + (1.0 - Z) * d.v_Z))
    FOC_r = None
    if spec.has_rd:
        FOC_r = (-marginal_utility
                 + p.psi_0 * p.psi_1 * knowledge_ratio_power(p, state, controls) * d.v_logR / controls.i_r)
    return FOC_d, FOC_g, FOC_r


def pde_rhs(spec, p, networks, state, jump_values, differentiate=None, controls=None):
    """HJB right side, delta v and first order condition residuals of one regime.

    Parameters
    ----------
    networks : mapping
        Network name (v_nn, i_g_nn, i_d_nn and, with R&D, i_r_nn) -> network.
    state : State
        Sampled states.
    jump_values : tuple
        From evaluate_jump_targets on the same state.
    differentiate : str, optional
        Which weights the result will be differentiated in: "value" (the value update: the
        controls are then constants), "controls" (the control update: v and its derivatives
        are then constants), or None (validation and simulation: nothing is recorded for
        differentiation, which is faster).
    controls : Controls, optional
        Controls at state that were computed before. If omitted, the control networks are evaluated.

    Returns
    -------
    HJBTerms
    """
    if differentiate not in ("value", "controls", None) or (differentiate == "controls" and controls is not None):
        raise ValueError("differentiate must be 'value', 'controls' or None, and 'controls' needs the control networks")
    X = network_input(spec.inputs, state, p)
    with torch.set_grad_enabled(differentiate == "value"):
        v, d = value_with_derivatives(spec, networks["v_nn"], X)
    if controls is None:
        with torch.set_grad_enabled(differentiate == "controls"):
            controls = controls_from_networks(spec, networks, X)
    with torch.set_grad_enabled(differentiate is not None):
        return _assemble(spec, p, state, jump_values, v, d, controls)


def _assemble(spec, p, state, jump_values, v, d, controls):
    """Put the HJB right side and the first order conditions together from v, its derivatives and the controls.

    Parameters
    ----------
    v : Tensor
    d : ValueDerivatives
    controls : Controls
        All at state. See pde_rhs for the other arguments.

    Returns
    -------
    HJBTerms
    """
    Z, xi = state.Z, torch.exp(state.log_xi)
    n_Y, n_YY = log_N_slopes(spec.damage, state.Y, state.lambda_3, p)
    h = distortions(spec, p, state, d)
    c = consumption(spec, p, state, controls)
    drift_logK, drift_Z, drift_Y, drift_logR = state_drifts(spec, p, state, controls, h)

    # Coefficients of the second derivatives of v.
    v_logKlogK_term = log_capital_variance(p, Z) / 2.0
    v_ZZ_term = 0.5 * Z**2 * (1 - Z)**2 * (p.sigma_g**2 + p.sigma_d**2)
    v_logKZ_term = -Z * (1 - Z)**2 * p.sigma_d**2 + Z**2 * (1.0 - Z) * p.sigma_g**2
    v_YY_term = 0.5 * p.varsigma**2 * emissions(p, state)**2

    # Flow utility delta (log c + log K), then drift and diffusion terms, then the cost of
    # the distortions. The last line of this block is the log N part of V = v - log N.
    flow = p.delta * (torch.log(floored(c, p)) + state.logK)
    rhs = (flow
           + drift_logK * d.v_logK + v_logKlogK_term * d.v_logKlogK
           + drift_Z * d.v_Z + v_ZZ_term * d.v_ZZ
           + v_logKZ_term * d.v_logKZ
           + d.v_Y * drift_Y + v_YY_term * d.v_YY
           + 0.5 * xi * (torch.pow(h.h_d, 2) + torch.pow(h.h_g, 2) + torch.pow(h.h_y, 2))
           + (-1.0) * (n_Y * drift_Y + n_YY * v_YY_term))
    if spec.has_rd:
        rhs = rhs + drift_logR * d.v_logR + 0.5 * p.sigma_r**2 * d.v_logRlogR + 0.5 * xi * torch.pow(h.h_r, 2)
    if jump_values:
        rhs = rhs + jump_terms(spec, p, jump_values, v, state)

    FOC_d, FOC_g, FOC_r = first_order_conditions(spec, p, state, controls, d, c)
    one_plus_theta_d_i_d, one_plus_theta_g_i_g = investment_arguments(p, controls)
    return HJBTerms(rhs, p.delta * v, d.v_Y, c, one_plus_theta_g_i_g, one_plus_theta_d_i_d,
                    FOC_d, FOC_g, FOC_r, d.v_logR)
