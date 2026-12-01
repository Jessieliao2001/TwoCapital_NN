"""Networks, the losses of one regime, the optimizer and the training loop.

Run as the training entry point of one regime (PyTorch environment, from the
folder that holds solver/):

    python -u -m solver.train REGIME RUN_FOLDER

The program reads RUN_FOLDER/output/run_parameters.txt and writes to
RUN_FOLDER/output/REGIME:

    weights_best.npz        weights at the validation with the lowest score, all networks of the regime
    weights_last.npz        weights after the last step
    training_history.csv    validation residuals, one row per validation
    constraint_batches.csv  number of steps in the constraint branch between validations
    training_functions.txt  one line: whether the training steps ran compiled
    training_state.pt       state from which an interrupted run continues, removed at the end
    loss_*_history.png      one plot per validation residual

The file has four parts: networks, one regime with its losses, optimizer, training.
"""
import copy
import math
import os
import pathlib
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import hjb
from .params import read_run_parameters
from .regimes import REGIMES, SOLVE_ORDER, dependencies

# Order of the networks in the activation lists of the parameters.
NETWORK_ORDER = ("v_nn", "i_g_nn", "i_d_nn", "i_r_nn")
WEIGHTS_BEST, WEIGHTS_LAST, TRAINING_STATE = "weights_best.npz", "weights_last.npz", "training_state.pt"
# Methods of RegimeModel that a training step calls. They contain no branch, so each can be compiled as a whole.
STEP_FUNCTIONS = ("evaluate_jump_targets", "controls_and_violations", "value_loss", "control_loss")


# ----------------------------------------------------------------------------
# Part 1. Networks
# ----------------------------------------------------------------------------

def activation(name, theta=None):
    """Return the activation function with the given name.

    Parameters
    ----------
    name : str
        "swish", "tanh", "softplus" or "bounded_tanh".
    theta : float, optional
        Adjustment cost parameter theta_d or theta_g, needed for "bounded_tanh" only.

    Returns
    -------
    callable
        Elementwise function on tensors. "bounded_tanh" is x -> 1 - (1 + 1/theta) / (exp(2x) + 1),
        a tanh shifted and scaled to the range (-1/theta, 1), so that log(1 + theta i) is finite
        for an investment rate i.
    """
    if name == "bounded_tanh":
        return lambda x: 1.0 - (1.0 + 1.0 / theta) / (torch.exp(2.0 * x) + 1.0)
    functions = {"swish": F.silu, "tanh": torch.tanh, "softplus": F.softplus}
    if name not in functions:
        raise ValueError(f"unknown activation {name}, expected one of {sorted(functions) + ['bounded_tanh']}")
    return functions[name]


def activation_derivatives(name, theta=None):
    """Return the activation function with the given name together with its first two derivatives.

    Parameters
    ----------
    name, theta
        As in activation.

    Returns
    -------
    callable
        z -> (phi(z), phi'(z), phi''(z)), elementwise on tensors.
    """
    phi = activation(name, theta)
    if name == "swish":
        # phi = z s with s the sigmoid of z.
        def derivatives(z):
            """Return (phi(z), phi'(z), phi''(z)) of swish for a tensor z, each of the shape of z."""
            s = torch.sigmoid(z)
            return phi(z), s * (1 + z * (1 - s)), s * (1 - s) * (2 + z * (1 - 2 * s))
    elif name == "tanh":
        def derivatives(z):
            """Return (phi(z), phi'(z), phi''(z)) of tanh for a tensor z, each of the shape of z."""
            t = phi(z)
            return t, 1 - t * t, -2 * t * (1 - t * t)
    elif name == "softplus":
        def derivatives(z):
            """Return (phi(z), phi'(z), phi''(z)) of softplus for a tensor z, each of the shape of z."""
            s = torch.sigmoid(z)
            return phi(z), s, s * (1 - s)
    else:
        # phi = 1 - a / (e + 1) with e = exp(2 z) and a = 1 + 1 / theta.
        def derivatives(z):
            """Return (phi(z), phi'(z), phi''(z)) of the bounded tanh for a tensor z, each of the shape of z."""
            e, a = torch.exp(2.0 * z), 1.0 + 1.0 / theta
            return phi(z), 2 * a * e / (e + 1) ** 2, 4 * a * e * (1 - e) / (e + 1) ** 3
    return derivatives


class FeedForwardSubNet(torch.nn.Module):
    """Feed forward network whose output layer sees the sum of the hidden layers.

    Forward pass: h_0 = B_0(x), h_k = B_k(phi(h_{k-1} W_k + b_k)) for the hidden layers,
    output psi((h_1 + ... + h_n) W + b). Each B_k is a batch normalisation layer that is
    always in evaluation mode: with its stored mean 0 and variance 1 it multiplies every
    column by a trained scale gamma and adds a trained shift beta.

    Parameters
    ----------
    num_inputs : int
        Width of the input.
    num_hiddens : sequence of int
        Units of the hidden layers.
    hidden_activation, output_activation : str
        Names of phi and psi, see activation.
    theta : float or None
        Argument of activation, for "bounded_tanh".
    batch_norm_epsilon : float
        Constant added to the stored variance inside the batch normalisation layers.
    """

    def __init__(self, num_inputs, num_hiddens, hidden_activation, output_activation, theta, batch_norm_epsilon):
        """Create the layers, see the class docstring for the arguments."""
        super().__init__()
        self.hidden_activation = activation(hidden_activation, theta)
        self.output_activation = activation(output_activation, theta)
        self.hidden_derivatives = activation_derivatives(hidden_activation, theta)
        self.output_derivatives = activation_derivatives(output_activation, theta)
        widths = (num_inputs,) + tuple(num_hiddens)
        self.bn_layers = torch.nn.ModuleList(torch.nn.BatchNorm1d(width, eps=batch_norm_epsilon) for width in widths)
        self.dense_layers = torch.nn.ModuleList(
            [torch.nn.Linear(widths[k], widths[k + 1]) for k in range(len(num_hiddens))]
            + [torch.nn.Linear(widths[-1], 1)])
        self.train()

    def train(self, mode=True):
        """Set the mode of the network. The batch normalisation layers stay in evaluation mode."""
        super().train(mode)
        for layer in self.bn_layers:
            layer.eval()
        return self

    def forward(self, x):
        """Return the output of shape (batch, 1) for an input of shape (batch, num_inputs)."""
        return self.forward_with_derivatives(x)[0]

    def forward_with_derivatives(self, x, columns=(), pairs=()):
        """Return the output and, on request, its first and second derivatives in some input columns.

        The derivatives are carried through the layers next to the values. A dense layer
        acts on them like on the values without its bias, a batch normalisation layer
        multiplies them by its scale, and an activation phi turns the derivatives z_j,
        z_jk of its argument into phi'(z) z_j and phi''(z) z_j z_k + phi'(z) z_jk.

        Parameters
        ----------
        x : Tensor
            Shape (batch, num_inputs).
        columns : tuple of int
            Input columns in which to differentiate. Empty: values only.
        pairs : tuple of (int, int)
            Second derivatives to return, each a pair of positions in columns.

        Returns
        -------
        y : Tensor
            Output, shape (batch, 1).
        first : Tensor or None
            Shape (len(columns), batch, 1): derivative of y in each column.
        second : Tensor or None
            Shape (len(pairs), batch, 1): second derivative of y for each pair.
        """
        if any(layer.training for layer in self.bn_layers):
            raise RuntimeError("a batch normalisation layer was switched to training mode")
        differentiate = len(columns) > 0
        h = self.bn_layers[0](x)
        if differentiate:
            left = torch.tensor([j for j, _ in pairs], dtype=torch.long, device=x.device)
            right = torch.tensor([k for _, k in pairs], dtype=torch.long, device=x.device)
            # Scale of every batch normalisation layer: its derivative in evaluation mode.
            scales = [layer.weight * torch.rsqrt(layer.running_var + layer.eps) for layer in self.bn_layers]
            # h_j: derivative of h in each requested column, shape (columns, 1 or batch, width).
            # After the first layer it is the scale of that column in its own place and zero elsewhere.
            selector = x.new_zeros((len(columns), 1, x.shape[1]))
            selector[range(len(columns)), 0, list(columns)] = 1.0
            h_j, h_jk = selector * scales[0], None
        sum_h = sum_j = sum_jk = None
        for k, dense in enumerate(self.dense_layers[:-1]):
            z = dense(h)
            if differentiate:
                z_j = h_j @ dense.weight.T
                a, a_1, a_2 = self.hidden_derivatives(z)
                h_jk_new = a_2 * z_j.index_select(0, left) * z_j.index_select(0, right)
                if h_jk is not None:
                    h_jk_new = h_jk_new + a_1 * (h_jk @ dense.weight.T)
                h_j, h_jk = a_1 * z_j * scales[k + 1], h_jk_new * scales[k + 1]
                sum_j = h_j if sum_j is None else sum_j + h_j
                sum_jk = h_jk if sum_jk is None else sum_jk + h_jk
            else:
                a = self.hidden_activation(z)
            h = self.bn_layers[k + 1](a)
            sum_h = h if sum_h is None else sum_h + h
        output = self.dense_layers[-1]
        z = output(sum_h)
        if not differentiate:
            return self.output_activation(z), None, None
        z_j, z_jk = sum_j @ output.weight.T, sum_jk @ output.weight.T
        y, y_1, y_2 = self.output_derivatives(z)
        return y, y_1 * z_j, y_2 * z_j.index_select(0, left) * z_j.index_select(0, right) + y_1 * z_jk

    def arrays(self):
        """Return the weights under the names used in weight files.

        Returns
        -------
        dict
            Name (bn_layers/0/gamma, dense_layers/0/kernel, ...) -> tensor that shares memory
            with the network. A dense kernel is the tensor as PyTorch stores it, (outputs, inputs).
            Weight files hold it transposed, (inputs, outputs).
        """
        arrays = {}
        for index, layer in enumerate(self.bn_layers):
            arrays[f"bn_layers/{index}/gamma"] = layer.weight
            arrays[f"bn_layers/{index}/beta"] = layer.bias
            arrays[f"bn_layers/{index}/moving_mean"] = layer.running_mean
            arrays[f"bn_layers/{index}/moving_variance"] = layer.running_var
        for index, layer in enumerate(self.dense_layers):
            arrays[f"dense_layers/{index}/kernel"] = layer.weight
            arrays[f"dense_layers/{index}/bias"] = layer.bias
        return arrays

    def export_arrays(self, prefix):
        """Return the weights as numpy arrays for a weight file, each name prefixed with prefix + "/"."""
        return {f"{prefix}/{name}": (tensor.detach().cpu().numpy().T.copy() if name.endswith("kernel")
                                     else tensor.detach().cpu().numpy().copy())
                for name, tensor in self.arrays().items()}

    def import_arrays(self, stored, prefix, source):
        """Copy the arrays named prefix + "/..." of a weight file into the network, keeping its precision.

        Raises ValueError if an array of the network is missing in the file or has another shape.
        """
        with torch.no_grad():
            for name, tensor in self.arrays().items():
                key = f"{prefix}/{name}"
                if key not in stored:
                    raise ValueError(f"{source}: {key} is missing")
                values = stored[key].T if name.endswith("kernel") else stored[key]
                if values.shape != tuple(tensor.shape):
                    raise ValueError(f"{source}: {key} has shape {values.shape}, expected {tuple(tensor.shape)}")
                tensor.copy_(torch.from_numpy(np.ascontiguousarray(values)))


def build_network(network_name, num_inputs, p):
    """Build one network with the layers, widths and activations of the parameters.

    Parameters
    ----------
    network_name : str
        "v_nn", "i_g_nn", "i_d_nn" or "i_r_nn".
    num_inputs : int
        Width of the network input of the regime.
    p : Params

    Returns
    -------
    FeedForwardSubNet
        With freshly initialised weights. Training then loads the warm start weights.
    """
    position = NETWORK_ORDER.index(network_name)
    theta = {"i_g_nn": p.theta_g, "i_d_nn": p.theta_d}.get(network_name)
    return FeedForwardSubNet(num_inputs, [p.num_neurons] * p.num_hidden_layers, p.hidden_activations[position],
                             p.output_activations[position], theta, p.batch_norm_epsilon)


# ----------------------------------------------------------------------------
# Part 2. One regime and its losses
# ----------------------------------------------------------------------------

def rms(x):
    """Root mean square over the batch.

    Parameters
    ----------
    x : Tensor

    Returns
    -------
    Tensor
        Scalar sqrt(mean(x^2)).
    """
    return torch.sqrt(torch.mean(torch.square(x)))


class RegimeModel(torch.nn.Module):
    """The networks of one regime and the frozen value networks of the regimes it can jump to.

    Parameters
    ----------
    spec : RegimeSpec
    p : Params
    output_folder : str or pathlib.Path, optional
        The output folder of the run. The value network of each regime that spec can jump
        to is read from <output_folder>/<Target>/weights_best.npz. May be omitted for a
        regime without jumps.

    Attributes
    ----------
    networks : torch.nn.ModuleDict
        v_nn, i_g_nn, i_d_nn and, with R&D, i_r_nn.
    continuations : torch.nn.ModuleDict
        Target regime name -> its trained value network, not trainable.
    """

    def __init__(self, spec, p, output_folder=None):
        """Build the networks of the regime and load the value networks of its jump targets."""
        super().__init__()
        self.spec = spec
        self.p = p
        self.networks = torch.nn.ModuleDict({name: build_network(name, spec.width, p) for name in spec.networks})
        self.continuations = torch.nn.ModuleDict()
        for target in dependencies(spec.name, p.pi):
            # The width of a continuation network comes from the record of the target regime.
            network = build_network("v_nn", REGIMES[target].width, p)
            file = pathlib.Path(output_folder) / target / WEIGHTS_BEST
            with np.load(file) as stored:
                network.import_arrays(stored, "v_nn", file)
            self.continuations[target] = network.requires_grad_(False)
        # The functions a training step calls, by name: the methods themselves, or their
        # compiled versions after compile_for_training.
        self.step_functions = {name: getattr(self, name) for name in STEP_FUNCTIONS}

    def value_parameters(self):
        """Return the list of parameters that the value optimizer updates: those of the value network."""
        return list(self.networks["v_nn"].parameters())

    def control_parameters(self):
        """Return the list of parameters that the control optimizer updates: all control networks together."""
        return [parameter for name in self.spec.control_networks for parameter in self.networks[name].parameters()]

    def save_weights(self, file):
        """Write the weights of all networks of the regime to one .npz file.

        Parameters
        ----------
        file : str or pathlib.Path
            File to write. Arrays are named <network>/<array>, dense kernels as (inputs, outputs).
        """
        arrays = {}
        for name in self.spec.networks:
            arrays.update(self.networks[name].export_arrays(name))
        np.savez(file, **arrays)

    def load_weights(self, file):
        """Read the weights of all networks of the regime from a file written by save_weights.

        Parameters
        ----------
        file : str or pathlib.Path
            Raises ValueError if an array of a network is missing or has another shape.
        """
        with np.load(file) as stored:
            for name in self.spec.networks:
                self.networks[name].import_arrays(stored, name, file)

    def evaluate(self, state):
        """Evaluate the networks at a batch of states.

        Parameters
        ----------
        state : State

        Returns
        -------
        v : Tensor
        controls : Controls
            See hjb.value_and_controls.
        """
        return hjb.value_and_controls(self.spec, self.p, self.networks, state)

    def evaluate_jump_targets(self, state):
        """Return the continuation values right after each jump at a batch of states (hjb.evaluate_jump_targets)."""
        return hjb.evaluate_jump_targets(self.spec, self.p, self.continuations, state)

    def pde_rhs(self, state, jump_values=None, differentiate=None, controls=None):
        """HJB right side and first order condition residuals at a batch of states.

        Parameters
        ----------
        state : State
        jump_values : tuple, optional
            From evaluate_jump_targets on the same state. Computed here if omitted.
        differentiate : str, optional
            "value", "controls" or None, see hjb.pde_rhs.
        controls : Controls, optional
            Controls at state that were computed before, see hjb.pde_rhs.

        Returns
        -------
        HJBTerms
        """
        if jump_values is None:
            jump_values = self.evaluate_jump_targets(state)
        return hjb.pde_rhs(self.spec, self.p, self.networks, state, jump_values, differentiate, controls)

    def _loss_dv_dY(self, terms, state):
        """Penalty on v_Y > 0 where Y > y_upper, plus the penalty offset.

        Parameters
        ----------
        terms : HJBTerms
        state : State

        Returns
        -------
        Tensor
            Shape (batch, 1): v_Y where both conditions hold, zero elsewhere, plus p.penalty_offset.
        """
        dtype = terms.v_Y.dtype
        return terms.v_Y * (state.Y > self.p.y_upper).to(dtype) * (terms.v_Y > 0).to(dtype) + self.p.penalty_offset

    def controls(self, state):
        """Evaluate the control networks at a batch of states.

        Parameters
        ----------
        state : State

        Returns
        -------
        Controls
            Differentiable in the weights of the control networks unless the caller switched that off.
        """
        return hjb.controls_from_networks(self.spec, self.networks,
                                          hjb.network_input(self.spec.inputs, state, self.p))

    def _constrained_quantities(self, state, controls):
        """Return the three quantities that must stay above p.log_argument_floor.

        Parameters
        ----------
        state : State
        controls : Controls

        Returns
        -------
        tuple of Tensor
            (c, 1 + theta_g i_g, 1 + theta_d i_d), each of shape (batch, 1).
        """
        one_plus_theta_d_i_d, one_plus_theta_g_i_g = hjb.investment_arguments(self.p, controls)
        return hjb.consumption(self.spec, self.p, state, controls), one_plus_theta_g_i_g, one_plus_theta_d_i_d

    @torch.no_grad()
    def controls_and_violations(self, state):
        """Evaluate the control networks and find the points that violate a constraint.

        Parameters
        ----------
        state : State

        Returns
        -------
        controls : Controls
            As constants.
        masks : tuple of Tensor
            For each quantity of _constrained_quantities, True where it lies below p.log_argument_floor.
        violations : Tensor
            Scalar, the number of True entries in the three masks. If it is positive, the
            batch is in the constraint branch.
        """
        controls = self.controls(state)
        masks = tuple(quantity < self.p.log_argument_floor
                      for quantity in self._constrained_quantities(state, controls))
        return controls, masks, masks[0].sum() + masks[1].sum() + masks[2].sum()

    def constraint_loss(self, state, controls, masks):
        """Loss of both updates in the constraint branch: the penalty on the violated constraints.

        Parameters
        ----------
        state : State
        controls : Controls
            At state.
        masks : tuple of Tensor
            From controls_and_violations on the same state: where each constraint is violated.

        Returns
        -------
        Tensor
            Scalar: root mean squares of -c, -(1 + theta_g i_g) and -(1 + theta_d i_d) on the
            violating points (zero elsewhere), each plus the penalty offset, added up. It depends
            on the control networks only.
        """
        loss = 0.0
        for quantity, mask in zip(self._constrained_quantities(state, controls), masks):
            loss = loss + rms(-quantity * mask.to(quantity.dtype) + self.p.penalty_offset)
        return loss

    def _foc_loss(self, terms):
        """Sum of the root mean squares of the first order condition residuals of an HJBTerms (a scalar tensor)."""
        loss = rms(terms.FOC_g) + rms(terms.FOC_d)
        return loss + rms(terms.FOC_r) if self.spec.has_rd else loss

    def value_loss(self, state, jump_values, controls):
        """Loss of the value update outside the constraint branch.

        Parameters
        ----------
        state : State
        jump_values : tuple
            From evaluate_jump_targets on the same state.
        controls : Controls
            From controls_and_violations on the same state: constants in this update.

        Returns
        -------
        Tensor
            Scalar: root mean squares of the HJB residual, of the first order condition
            residuals and of the two sign penalties, added up.
        """
        terms = self.pde_rhs(state, jump_values, differentiate="value", controls=controls)
        loss = rms(terms.rhs - terms.delta_v) + self._foc_loss(terms) + rms(self._loss_dv_dY(terms, state))
        if self.spec.has_rd:
            # Penalty on v_logR < 0. It is part of the value loss but not of the validation residuals.
            loss = loss + rms(terms.v_logR * (terms.v_logR < 0.0).to(terms.v_logR.dtype) + self.p.penalty_offset)
        return loss

    def control_loss(self, state, jump_values):
        """Loss of the control update outside the constraint branch.

        Parameters
        ----------
        state : State
        jump_values : tuple
            From evaluate_jump_targets on the same state.

        Returns
        -------
        Tensor
            Scalar: minus the mean HJB residual (the controls maximise the HJB right side)
            plus the root mean squares of the first order condition residuals.
        """
        terms = self.pde_rhs(state, jump_values, differentiate="controls")
        return -torch.mean(terms.rhs - terms.delta_v) + self._foc_loss(terms)

    def value_update(self, state, jump_values, controls, masks, constrained):
        """Loss of the value update on one batch and its gradient.

        Parameters
        ----------
        state : State
        jump_values : tuple
            From evaluate_jump_targets on the same state.
        controls, masks
            From controls_and_violations on the same state.
        constrained : bool
            Whether the batch is in the constraint branch.

        Returns
        -------
        loss : Tensor
            Scalar.
        gradients : sequence of Tensor
            One per entry of value_parameters(). In the constraint branch the loss is the penalty
            on the violations, which does not depend on the value network: the gradient is then
            zero, and Adam still moves the weights through its first moment.
        """
        if constrained:
            with torch.no_grad():
                loss = self.constraint_loss(state, controls, masks)
            return loss, [torch.zeros_like(parameter) for parameter in self.value_parameters()]
        loss = self.step_functions["value_loss"](state, jump_values, controls)
        return loss, torch.autograd.grad(loss, self.value_parameters())

    def control_update(self, state, jump_values, masks, constrained):
        """Loss of the control update on one batch and its gradient.

        Parameters
        ----------
        state, jump_values, masks, constrained
            As in value_update. The control networks are evaluated again here, now with their
            weights recorded for differentiation, and v comes from the value network as it is now.

        Returns
        -------
        loss : Tensor
            Scalar.
        gradients : sequence of Tensor
            One per entry of control_parameters().
        """
        if constrained:
            loss = self.constraint_loss(state, self.controls(state), masks)
        else:
            loss = self.step_functions["control_loss"](state, jump_values)
        return loss, torch.autograd.grad(loss, self.control_parameters())

    def validation_residuals(self, state):
        """Root mean square residuals on one batch.

        Returns
        -------
        tuple of Tensor
            HJB residual, FOC_d, FOC_g, FOC_r with R&D, and the penalty on v_Y > 0 above
            y_upper, in the order of spec.residual_names.
        """
        terms = self.pde_rhs(state)
        residuals = (rms(terms.rhs - terms.delta_v), rms(terms.FOC_d), rms(terms.FOC_g))
        if self.spec.has_rd:
            residuals += (rms(terms.FOC_r),)
        return residuals + (rms(self._loss_dv_dY(terms, state)),)

    def _trial(self, functions, state):
        """Call the four step functions once on a batch, with the two gradients, and return the two losses.

        Parameters
        ----------
        functions : dict
            Name in STEP_FUNCTIONS -> function.
        state : State

        Returns
        -------
        tuple of float
            (value loss, control loss) outside the constraint branch, whatever the batch.
        """
        jump_values = functions["evaluate_jump_targets"](state)
        controls, _, _ = functions["controls_and_violations"](state)
        loss_v = functions["value_loss"](state, jump_values, controls)
        torch.autograd.grad(loss_v, self.value_parameters())
        loss_c = functions["control_loss"](state, jump_values)
        torch.autograd.grad(loss_c, self.control_parameters())
        return float(loss_v.detach()), float(loss_c.detach())

    def compile_for_training(self, state):
        """Switch the four functions of a training step to compiled versions, if that works here.

        torch.compile turns a function of many small tensor operations into a few compiled
        loops, which makes a training step several times faster. The compiled functions
        compute the same formulas. Their results differ from the uncompiled ones by rounding.
        They are used for the training steps only: validation and simulation always use the
        uncompiled functions.

        Parameters
        ----------
        state : State
            A batch of the training batch size. The functions are compiled for it and tried on
            it once, and their losses are compared with those of the uncompiled functions.

        Returns
        -------
        compiled : bool
            True if the compiled functions are now in step_functions. False if compiling or the
            trial raised an error (for example no C++ compiler on the machine), or if a compiled
            loss differs from the uncompiled one by more than p.compile_tolerance times the
            value loss: the model then keeps its uncompiled functions.
        message : str
            One line that says what happened.
        """
        plain = {name: getattr(self, name) for name in STEP_FUNCTIONS}
        try:
            compiled = {name: torch.compile(function) for name, function in plain.items()}
            reference, trial = self._trial(plain, state), self._trial(compiled, state)
        except Exception as error:   # any failure of the compiler: training continues uncompiled
            return False, f"not compiled, compiling or the trial failed: {type(error).__name__}: {error}"
        scale = abs(reference[0])
        differences = [0.0 if a == b or (math.isnan(a) and math.isnan(b)) else abs(a - b) / scale
                       for a, b in zip(reference, trial)]
        if not max(differences) <= self.p.compile_tolerance:
            return False, f"not compiled, losses differ from the uncompiled ones by {max(differences):.2e} of the value loss"
        self.step_functions = compiled
        return True, f"compiled, losses agree with the uncompiled ones to {max(differences):.1e} of the value loss"


def large_sample_validation(model, generator):
    """Average the validation residuals over p.validation_batches fresh batches of p.validation_batch_size points.

    Returns
    -------
    tuple of float
        One mean per residual, in the order of model.validation_residuals.
    """
    p = model.p
    batches = [model.validation_residuals(hjb.sample_state(p, p.validation_batch_size, generator))
               for _ in range(p.validation_batches)]
    return tuple(float(torch.mean(torch.stack([batch[i] for batch in batches]))) for i in range(len(batches[0])))


def validation_score(residuals, control_weight):
    """Combine validation residuals into one score.

    Parameters
    ----------
    residuals : tuple of float
        From large_sample_validation.
    control_weight : float
        Weight of the first order condition residuals.

    Returns
    -------
    float
        The first residual (HJB) plus the last (penalty on v_Y) plus control_weight times
        the first order condition residuals in between. Infinite if that is not finite.
    """
    score = residuals[0] + control_weight * sum(residuals[1:-1]) + residuals[-1]
    return score if math.isfinite(score) else float("inf")


# ----------------------------------------------------------------------------
# Part 3. Optimizer
# ----------------------------------------------------------------------------

def learning_rate_at(step, base_lr, p):
    """Learning rate of the update number step (the first update has step 0).

    Linear from 0 to base_lr over the first p.warmup_fraction of the p.num_iterations
    steps, then half a cosine down to 0 at the last step.

    Parameters
    ----------
    step : int
    base_lr : float
    p : Params

    Returns
    -------
    float
    """
    warmup_steps = max(1, int(p.num_iterations * p.warmup_fraction))
    if step < warmup_steps:
        return base_lr * step / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, p.num_iterations - warmup_steps))
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * progress))


def base_learning_rates(p, spec):
    """Return the base learning rates (value network, control networks) of a regime.

    The control rate is p.control_learning_rate in the regimes with R&D and
    p.control_learning_rate_post_tech in the two regimes after the last technology jump.
    """
    return p.value_learning_rate, (p.control_learning_rate if spec.has_rd else p.control_learning_rate_post_tech)


class Adam:
    """Adam with gradient clipping, in the form in which Keras applies it.

    With t the number of updates including this one and lr the scheduled rate:
    a = lr sqrt(1 - beta_2^t) / (1 - beta_1^t), m += (g - m)(1 - beta_1),
    s += (g^2 - s)(1 - beta_2), w -= a m / (sqrt(s) + epsilon). torch.optim.Adam places
    epsilon differently, which changes the update of weights with very small gradients.

    Parameters
    ----------
    parameters : list of torch.nn.Parameter
        Updated in place.
    base_lr : float
        Base rate of the schedule learning_rate_at.
    p : Params
        Gives the schedule, the clip norm and the Adam constants.
    """

    def __init__(self, parameters, base_lr, p):
        """Start with zero moments and zero updates applied."""
        self.parameters = list(parameters)
        self.base_lr = base_lr
        self.p = p
        self.iterations = 0
        # The moments of all parameters are kept as one vector each, so that an update is a
        # handful of operations whatever the number of parameter tensors.
        size = sum(parameter.numel() for parameter in self.parameters)
        self.first_moment = self.parameters[0].new_zeros(size)
        self.second_moment = self.parameters[0].new_zeros(size)

    @torch.no_grad()
    def apply_gradients(self, gradients):
        """Clip the gradients by their joint norm, then apply one update.

        Parameters
        ----------
        gradients : sequence of Tensor
            One gradient per parameter. A gradient that is identically zero still moves
            its parameter through the first moment.

        Returns
        -------
        float
            Joint gradient norm before clipping.
        """
        p = self.p
        for parameter, gradient in zip(self.parameters, gradients):
            parameter.grad = gradient
        # If the joint norm exceeds the clip norm, all gradients are scaled so that it equals the clip norm.
        if p.gradient_clip_norm > 0:
            norm = torch.nn.utils.clip_grad_norm_(self.parameters, p.gradient_clip_norm)
        else:
            norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in gradients]))
        g = torch.cat([parameter.grad.reshape(-1) for parameter in self.parameters])
        m, s = self.first_moment, self.second_moment
        m.add_((g - m) * (1 - p.adam_beta_1))
        s.add_((torch.square(g) - s) * (1 - p.adam_beta_2))
        update = (m * self.step_size()) / (torch.sqrt(s) + p.adam_epsilon)
        start = 0
        for parameter in self.parameters:
            parameter.sub_(update[start:start + parameter.numel()].view_as(parameter))
            start += parameter.numel()
        self.iterations += 1
        return float(norm)

    def step_size(self):
        """Return a = lr sqrt(1 - beta_2^t) / (1 - beta_1^t) of the next update, t being its number counted from 1.

        Computed in the precision of the parameters, as Keras does.
        """
        p, dtype = self.p, self.parameters[0].dtype
        t = torch.tensor(self.iterations + 1, dtype=dtype)
        beta_1_power = torch.pow(torch.tensor(p.adam_beta_1, dtype=dtype), t)
        beta_2_power = torch.pow(torch.tensor(p.adam_beta_2, dtype=dtype), t)
        lr = torch.tensor(learning_rate_at(self.iterations, self.base_lr, p), dtype=dtype)
        return lr * torch.sqrt(1 - beta_2_power) / (1 - beta_1_power)

    def state_dict(self):
        """Return the state needed to continue: update count and the two moments."""
        return {"iterations": self.iterations, "first_moment": self.first_moment.clone(),
                "second_moment": self.second_moment.clone()}

    def load_state_dict(self, state):
        """Restore a state returned by state_dict."""
        self.iterations = int(state["iterations"])
        for own, stored in ((self.first_moment, state["first_moment"]), (self.second_moment, state["second_moment"])):
            if stored.shape != own.shape:
                raise ValueError(f"saved moment has shape {tuple(stored.shape)}, expected {tuple(own.shape)}")
            own.copy_(stored)


# ----------------------------------------------------------------------------
# Part 4. Training
# ----------------------------------------------------------------------------

def seed_everything(seed):
    """Make every random draw of the program a function of one seed.

    Sets the global seeds of Python, numpy and PyTorch (the initial network weights
    use the latter) and builds the two generators from which all states are sampled.

    Parameters
    ----------
    seed : int

    Returns
    -------
    training_generator, validation_generator : torch.Generator
        Sources of the training batches and of the validation batches.
    """
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    generator_seeds = torch.randint(0, 2**31 - 1, (2,))
    return (torch.Generator().manual_seed(int(generator_seeds[0])),
            torch.Generator().manual_seed(int(generator_seeds[1])))


def train_step(model, state, optimizers):
    """One value update, then one control update on the same batch.

    Parameters
    ----------
    model : RegimeModel
    state : State
        One training batch.
    optimizers : tuple of Adam
        Optimizer of the value network and optimizer of all control networks together.

    Returns
    -------
    loss_v, loss_c : float
        Value loss and control loss on the batch.
    constrained : bool
        Whether the batch was in the constraint branch, where both updates use the penalty
        on the violated constraints instead of their loss.
    """
    # The continuation values depend on no trained parameter: computed once for both updates.
    jump_values = model.step_functions["evaluate_jump_targets"](state)
    # The control networks do not change before the control update, so one evaluation decides
    # for both updates whether the batch is in the constraint branch.
    controls, masks, violations = model.step_functions["controls_and_violations"](state)
    constrained = int(violations) > 0
    loss_v, gradients = model.value_update(state, jump_values, controls, masks, constrained)
    optimizers[0].apply_gradients(gradients)
    # The control loss is evaluated with the value network that was just updated.
    loss_c, gradients = model.control_update(state, jump_values, masks, constrained)
    optimizers[1].apply_gradients(gradients)
    return float(loss_v.detach()), float(loss_c.detach()), constrained


def warm_start(model, p):
    """Load the warm start weights of the regime into the model.

    Parameters
    ----------
    model : RegimeModel
    p : Params
        The file is <p.pretrained_folder>/<legacy folder of the regime>/weights_best.npz.
    """
    model.load_weights(pathlib.Path(p.pretrained_folder) / model.spec.legacy_folder / WEIGHTS_BEST)


def write_history(folder, spec, history, constraint_counts):
    """Write training_history.csv and constraint_batches.csv. Nothing is written before the first validation.

    Parameters
    ----------
    folder : pathlib.Path
        Output folder of the regime.
    spec : RegimeSpec
    history : list
        Rows [step, residuals..., elapsed seconds].
    constraint_counts : list
        Rows [step, number of steps in the constraint branch since the previous validation].
    """
    if not history:
        return
    names = spec.residual_names
    np.savetxt(folder / "training_history.csv", np.atleast_2d(history),
               fmt=["%d"] + ["%.5e"] * len(names) + ["%d"], delimiter=",",
               header="step," + ",".join(names) + ",elapsed_time", comments="")
    np.savetxt(folder / "constraint_batches.csv", np.atleast_2d(constraint_counts), fmt="%d", delimiter=",",
               header="step,steps_in_constraint_branch", comments="")


def plot_history(folder, spec, history):
    """Plot each validation residual against the validation index, on logarithmic axes.

    Parameters
    ----------
    folder : pathlib.Path
        Output folder of the regime. One file loss_<name>_history.png per residual.
    spec : RegimeSpec
    history : list
        Rows [step, residuals..., elapsed seconds]. Nothing is plotted if it is empty.
    """
    if not history:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    history = np.atleast_2d(history)
    for column, name in enumerate(spec.residual_names, start=1):
        plt.figure()
        plt.title(f"Validation residual: {name[len('loss_'):]}")
        plt.plot(history[:, column])
        plt.xscale("log")
        plt.yscale("log")
        plt.savefig(folder / f"{name}_history.png")
        plt.close()


def save_training_state(file, model, optimizers, generators, progress):
    """Save everything needed to continue an interrupted run, replacing the previous file in one move.

    Parameters
    ----------
    file : pathlib.Path
    model : RegimeModel
    optimizers : tuple of Adam
    generators : tuple of torch.Generator
    progress : dict
        Next step, best score, best weights and their step, history, constraint counts, elapsed time.
    """
    state = {"networks": model.networks.state_dict(),
             "optimizers": [optimizer.state_dict() for optimizer in optimizers],
             "generators": [generator.get_state() for generator in generators],
             "progress": progress}
    temporary = file.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, file)


def load_training_state(file, model, optimizers, generators):
    """Restore a state written by save_training_state.

    Parameters
    ----------
    file : pathlib.Path
    model : RegimeModel
    optimizers : tuple of Adam
    generators : tuple of torch.Generator
        All three are set to the saved state in place.

    Returns
    -------
    dict
        The progress dictionary of save_training_state.
    """
    state = torch.load(file, weights_only=False)
    model.networks.load_state_dict(state["networks"])
    for optimizer, optimizer_state in zip(optimizers, state["optimizers"]):
        optimizer.load_state_dict(optimizer_state)
    for generator, generator_state in zip(generators, state["generators"]):
        generator.set_state(generator_state)
    return state["progress"]


def train(model, p, folder, generators):
    """Run the training loop of one regime and write its output files.

    Every step: one batch, one value update, one control update. Every p.logging_frequency
    steps: validation on fresh batches, and the weights with the lowest validation score so
    far are kept as the result. Every p.checkpoint_frequency steps the training state is saved,
    and a run that finds such a state in its folder continues from it.

    Parameters
    ----------
    model : RegimeModel
    p : Params
    folder : pathlib.Path
        Output folder of the regime.
    generators : tuple of torch.Generator
        From seed_everything: source of the training batches, source of the validation batches.

    Returns
    -------
    numpy.ndarray
        The training history, one row per validation.
    """
    folder.mkdir(parents=True, exist_ok=True)
    spec = model.spec
    training_generator, validation_generator = generators
    value_lr, control_lr = base_learning_rates(p, spec)
    optimizers = (Adam(model.value_parameters(), value_lr, p), Adam(model.control_parameters(), control_lr, p))

    def validate():
        """Validation residuals on fresh batches and their score."""
        residuals = large_sample_validation(model, validation_generator)
        return residuals, validation_score(residuals, p.validation_control_weight)

    state_file = folder / TRAINING_STATE
    start_time = time.time()
    if state_file.exists():
        progress = load_training_state(state_file, model, optimizers, generators)
        print(f"continuing from step {progress['next_step']} ({state_file})", flush=True)
    else:
        warm_start(model, p)
        # The warm start weights are the first candidate for the best weights.
        _, score = validate()
        progress = {"next_step": 0, "min_score": score, "best": copy.deepcopy(model.networks.state_dict()),
                    "best_step": -1, "history": [], "constraint_counts": [], "elapsed": 0.0,
                    "pending_constraints": 0}
        print(f"validation score of the warm start weights {score:.6e}", flush=True)

    if p.compile_training:
        # The trial batch comes from a copy of the training generator, which itself does not advance.
        trial_generator = torch.Generator()
        trial_generator.set_state(training_generator.get_state())
        _, message = model.compile_for_training(hjb.sample_state(p, p.batch_size, trial_generator))
    else:
        message = "not compiled, compile_training is no"
    # Whether the steps ran compiled is part of the result: it changes the rounding.
    (folder / "training_functions.txt").write_text(message + "\n")
    print(f"training functions: {message} ({time.time() - start_time:.0f} seconds since the start)", flush=True)

    # The elapsed time counts from the start of the program, plus the time before an interruption.
    start_time -= progress["elapsed"]
    for step in range(progress["next_step"], p.num_iterations):
        state = hjb.sample_state(p, p.batch_size, training_generator)
        _, _, constrained = train_step(model, state, optimizers)
        progress["pending_constraints"] += constrained
        if step % p.logging_frequency == 0:
            residuals, score = validate()
            if not math.isfinite(score):
                print(f"stopping at step {step}: a validation residual is not finite", flush=True)
                break
            if score < progress["min_score"]:
                progress.update(min_score=score, best=copy.deepcopy(model.networks.state_dict()), best_step=step)
            progress["history"].append([step, *residuals, time.time() - start_time])
            progress["constraint_counts"].append([step, progress["pending_constraints"]])
            progress["pending_constraints"] = 0
            write_history(folder, spec, progress["history"], progress["constraint_counts"])
        if (step + 1) % p.checkpoint_frequency == 0 and step + 1 < p.num_iterations:
            progress.update(next_step=step + 1, elapsed=time.time() - start_time)
            save_training_state(state_file, model, optimizers, generators, progress)
            print(f"step {step + 1}: training state saved after {progress['elapsed']:.0f} seconds", flush=True)

    # Weights of the last step, then the weights with the best validation score as the result.
    model.save_weights(folder / WEIGHTS_LAST)
    model.networks.load_state_dict(progress["best"])
    model.save_weights(folder / WEIGHTS_BEST)
    write_history(folder, spec, progress["history"], progress["constraint_counts"])
    plot_history(folder, spec, progress["history"])
    state_file.unlink(missing_ok=True)
    print(f"best validation score {progress['min_score']:.6e} at step {progress['best_step']} "
          f"(-1: the warm start weights), {time.time() - start_time:.0f} seconds", flush=True)
    return np.array(progress["history"])


def main(arguments=None):
    """Train the regime named on the command line: python -m solver.train REGIME RUN_FOLDER."""
    arguments = sys.argv[1:] if arguments is None else arguments
    if len(arguments) != 2 or arguments[0] not in REGIMES:
        sys.exit(f"usage: python -m solver.train REGIME RUN_FOLDER, with REGIME one of {', '.join(SOLVE_ORDER)}")
    regime_name, run_folder = arguments[0], pathlib.Path(arguments[1])
    p = read_run_parameters(run_folder)
    # Each regime has its own seed, a function of the one seed of the run. Two runs with
    # different seeds share no regime seed.
    seed = p.seed * len(SOLVE_ORDER) + SOLVE_ORDER.index(regime_name)
    generators = seed_everything(seed)
    model = RegimeModel(REGIMES[regime_name], p, run_folder / "output")
    print(f"regime {regime_name}, seed {seed}, torch {torch.__version__}, {torch.get_num_threads()} threads",
          flush=True)
    train(model, p, run_folder / "output" / regime_name, generators)


if __name__ == "__main__":
    main()
