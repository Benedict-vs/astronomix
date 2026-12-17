"""
Per-cell astrochemistry as an operator-split source term.

Once per hydro step this module reacts the chemical species carried in the state
array. The species advect with the flow as passive volumetric densities (handled
by the finite-volume solver); here we freeze the fluid and, in every cell,
integrate a carbox reaction network over the hydro time step with a stiff Diffrax
solver. Concretely the driver:

  1. reads the species block and the local temperature from the primitive state,
  2. crosses the unit boundary from astronomix code units into the CGS units the
     network expects (number densities in cm^-3, temperature in Kelvin, time in
     seconds),
  3. integrates the network per cell (vmapped over the grid), and
  4. writes the updated species back into the state array.

The carbox network is reassembled from the static structure held in the
configuration and the dynamic array leaves held in the parameters, mirroring how
the neural-network cooling curve is embedded (see ``_modules/_cooling``).

When ``chemistry_config.thermochemistry`` is enabled the temperature is evolved
*together* with the abundances (an extra ODE variable per cell), and the evolved
temperature is converted back into the pressure field — so chemistry and hydro
exchange energy. When it is disabled the species react at a fixed temperature and
the energy field is left untouched. The reaction is the same in both solvers;
what differs is how they move the species between two reactions (the
finite-difference solver: ``_species_transport.py``).

WARNING: The network integration uses Diffrax, which is an optional dependency.
It is imported lazily inside the driver so that ``import astronomix`` does not
require Diffrax (or carbox) when the chemistry module is inactive.
"""

# general
import math
from functools import partial

# jax
import jax
import jax.numpy as jnp

# astronomix constants
from astronomix._modules._chemistry.chemistry_options import EMULATOR, KVAERNO5
from astronomix.option_classes.simulation_config import STATE_TYPE

# astronomix containers
from astronomix._modules._chemistry.chemistry_options import ChemistryConfig
from astronomix.option_classes.simulation_params import SimulationParams
from astronomix.variable_registry.registered_variables import RegisteredVariables

# astronomix functions
from astronomix._modules._chemistry._thermochemistry import temperature_derivative
from astronomix._modules._cooling._cooling import (
    get_pressure_from_temperature,
    get_temperature_from_pressure,
)


def make_vector_field(
    reaction_network,
    rate_modifier_a,
    rate_modifier_b,
    cosmic_ray_rate,
    fuv_field,
    visual_extinction,
    thermochemistry,
    adiabatic_index,
    dust_to_gas_ratio,
    hydrogen_molecule_formation_rate_coefficient,
    hydrogen_index,
    molecular_hydrogen_index,
    electron_index,
    atomic_oxygen_index,
    ionized_hydrogen_index,
    helium_index,
    ionized_carbon_index,
    co_cooling,
    carbon_monoxide_index,
    co_cooling_table,
    co_cooling_bounds,
):
    """The per-cell chemistry right-hand side ``f(t, state, args)`` with its parameters closed over.

    The same function that ``_advance_single_cell`` hands to diffrax (abundances clamped at zero, temperature
    clipped to [3, 1e9] K before the network evaluates; with ``thermochemistry`` the state carries the temperature
    as its last element). Exposed so that the fused Warp solver of ``_warp_stiff`` can translate it with CONCRETE
    parameters at set-up time (2026-10-12).

    ``args`` is ``None`` or a length-one vector with the radiation field of the cell, as a factor on the radiation
    the parameters describe (``ChemistryConfig.radiation_field_per_cell``): a KROME network scales its photo-reactions,
    its Habing flux and its radiation user variables with it; for any other network ``fuv_field`` is multiplied by it.
    With ``None`` the function is the one it was before the factor existed, operation for operation.
    """
    def chemistry_derivative(time, abundances, temperature_kelvin, radiation_scale=None):
        # A network that is safe for the slightly negative abundances an implicit solver probes can opt out of
        # the clamp, whose kink at zero stalls the solve once a species decays to zero (KROME networks do).
        if not getattr(reaction_network, "accepts_negative_abundances", False):
            abundances = jnp.maximum(abundances, 0.0)
        temperature_kelvin = jnp.clip(temperature_kelvin, 3.0, 1.0e9)
        if radiation_scale is None:
            return reaction_network(time, abundances, temperature_kelvin, cosmic_ray_rate, fuv_field, visual_extinction,
                                    rate_modifier_a, rate_modifier_b)
        if getattr(reaction_network, "scales_its_radiation", False):
            return reaction_network(time, abundances, temperature_kelvin, cosmic_ray_rate, fuv_field, visual_extinction,
                                    rate_modifier_a, rate_modifier_b, radiation_scale=radiation_scale)
        return reaction_network(time, abundances, temperature_kelvin, cosmic_ray_rate, fuv_field * radiation_scale,
                                visual_extinction, rate_modifier_a, rate_modifier_b)

    if thermochemistry:
        def vector_field(time, state, args):
            radiation_scale = None if args is None else args[0]
            abundances = state[:-1]
            temperature_kelvin = state[-1]
            abundance_derivative = chemistry_derivative(time, abundances, temperature_kelvin, radiation_scale)
            if getattr(reaction_network, "own_thermochemistry", False):
                # a network with its own heating and cooling (KROME networks)
                if radiation_scale is None:
                    temperature_rate = reaction_network.temperature_derivative(
                        abundances, temperature_kelvin, adiabatic_index, cosmic_ray_rate, fuv_field
                    )
                else:
                    temperature_rate = reaction_network.temperature_derivative(
                        abundances, temperature_kelvin, adiabatic_index, cosmic_ray_rate, fuv_field,
                        radiation_scale=radiation_scale,
                    )
            else:
                cell_fuv_field = fuv_field if radiation_scale is None else fuv_field * radiation_scale
                temperature_rate = temperature_derivative(
                    abundances, temperature_kelvin, adiabatic_index, cosmic_ray_rate, cell_fuv_field, dust_to_gas_ratio,
                    hydrogen_molecule_formation_rate_coefficient, hydrogen_index, molecular_hydrogen_index, electron_index,
                    atomic_oxygen_index, ionized_hydrogen_index, helium_index, ionized_carbon_index, co_cooling,
                    carbon_monoxide_index, co_cooling_table, co_cooling_bounds)
            return jnp.concatenate([abundance_derivative, jnp.reshape(temperature_rate, (1,))])
    else:
        def vector_field(time, abundances, args):
            # fixed temperature: not supported by the fused path (T would have to be a per-cell parameter)
            raise NotImplementedError("make_vector_field needs thermochemistry=True")
    return vector_field


def _advance_single_cell(
    cell_abundances,
    cell_temperature_kelvin,
    time_step_seconds,
    reaction_network,
    rate_modifier_a,
    rate_modifier_b,
    cosmic_ray_rate,
    fuv_field,
    visual_extinction,
    absolute_tolerance,
    relative_tolerance,
    solver,
    max_steps,
    thermochemistry,
    adiabatic_index,
    dust_to_gas_ratio,
    hydrogen_molecule_formation_rate_coefficient,
    hydrogen_index,
    molecular_hydrogen_index,
    electron_index,
    atomic_oxygen_index,
    ionized_hydrogen_index,
    helium_index,
    ionized_carbon_index,
    co_cooling,
    carbon_monoxide_index,
    co_cooling_table,
    co_cooling_bounds,
    radiation_scale=None,
    return_success=False,
):
    """Advance one cell's chemistry over ``time_step_seconds`` with a stiff solve.

    This is the 0-D box integration carbox performs, reduced to a single short
    step so it can serve as an operator-split source term (no snapshot grid, just
    integrate from zero to the hydro time step and read the end state). It is
    written for a single cell and vmapped over the grid by the driver.

    With ``thermochemistry`` enabled the integrated state is the abundances with
    the temperature (Kelvin) appended as a final element, so the temperature
    evolves under net heating/cooling while the reaction rates see the changing
    temperature. Otherwise only the abundances are integrated, at fixed
    temperature.

    Args:
        cell_abundances: Absolute species number densities [cm^-3] for this cell.
        cell_temperature_kelvin: Gas temperature in Kelvin for this cell.
        time_step_seconds: Chemistry sub-step length in seconds (the hydro step).
        reaction_network: The reassembled carbox ``JNetwork`` right-hand side.
        rate_modifier_a: Per-reaction multiplicative rate modifier.
        rate_modifier_b: Per-reaction additive rate modifier.
        cosmic_ray_rate: Cosmic-ray ionization rate [s^-1].
        fuv_field: FUV radiation field strength (Draine units).
        visual_extinction: Visual extinction Av [mag].
        absolute_tolerance: Absolute tolerance for the stiff solver.
        relative_tolerance: Relative tolerance for the stiff solver.
        solver: The Diffrax solver instance to integrate with.
        max_steps: Maximum internal Diffrax steps.
        thermochemistry: When True, evolve the temperature alongside the species.
        adiabatic_index: The adiabatic index gamma (for dT/dt).
        dust_to_gas_ratio: The dust-to-gas mass ratio (for photoelectric heating).
        hydrogen_molecule_formation_rate_coefficient: H + H -> H2 grain formation
            rate coefficient [cm^3 s^-1] (for H2 formation heating).
        hydrogen_index: Index of atomic H in the abundances (or -1).
        molecular_hydrogen_index: Index of H2 (or -1).
        electron_index: Index of the electron (or -1).
        atomic_oxygen_index: Index of atomic O (or -1).
        ionized_hydrogen_index: Index of H+ (or -1).
        helium_index: Index of He (or -1).
        ionized_carbon_index: Index of C+ (or -1).
        co_cooling: Whether to add tabulated CO rotational cooling.
        carbon_monoxide_index: Index of CO (or -1).
        co_cooling_table: The 3D CO cooling table.
        co_cooling_bounds: The CO table grid limits.
        radiation_scale: The radiation field of this cell as a factor on the
            radiation the parameters describe (see :func:`make_vector_field`);
            ``None`` for none. Needs ``thermochemistry``.
        return_success: Also return whether the solve reached the end of the
            step with a finite state (``ChemistryConfig.count_unfinished_cells``).

    Returns:
        The end-of-step cell state: the updated abundances [cm^-3] alone, or the
        abundances with the updated temperature [K] appended when
        ``thermochemistry`` is enabled; with ``return_success`` the pair
        ``(state, finished)``.
    """

    # Diffrax is an optional dependency; keep the import local so the package
    # imports without it when chemistry is inactive.
    import diffrax as dx

    # Diffrax's implicit solve goes through Lineax, whose structural check is
    # sharding-strict on jax 0.10 and would otherwise block the solve under any
    # mesh; make it sharding-agnostic so the chemistry can run multi-GPU.
    from ._sharding_compat import ensure_lineax_sharding_compatibility

    ensure_lineax_sharding_compatibility()

    # The chemistry right-hand side; the physical parameters shared across cells
    # are closed over rather than threaded through Diffrax ``args``.
    def chemistry_derivative(time, abundances, temperature_kelvin):
        # The stiff solver probes intermediate states that can transiently
        # overshoot to negative abundances or a non-physical temperature; clamp
        # both before the network evaluates its rate products (T enters the
        # Arrhenius/temperature-dependent rates), so a pathological cell cannot
        # emit NaNs/infs that would poison the whole vmapped solve. Physical
        # states are untouched.
        # A network that is safe for the slightly negative abundances an implicit solver probes can opt out of
        # the clamp, whose kink at zero stalls the solve once a species decays to zero (KROME networks do).
        if not getattr(reaction_network, "accepts_negative_abundances", False):
            abundances = jnp.maximum(abundances, 0.0)
        temperature_kelvin = jnp.clip(temperature_kelvin, 3.0, 1.0e9)
        return reaction_network(
            time,
            abundances,
            temperature_kelvin,
            cosmic_ray_rate,
            fuv_field,
            visual_extinction,
            rate_modifier_a,
            rate_modifier_b,
        )

    if thermochemistry:
        # State = [abundances, temperature]; the temperature evolves under net
        # heating/cooling and feeds back into the reaction rates.
        def vector_field(time, state, args):
            abundances = state[:-1]
            temperature_kelvin = state[-1]
            abundance_derivative = chemistry_derivative(
                time,
                abundances,
                temperature_kelvin,
            )
            if getattr(reaction_network, "own_thermochemistry", False):
                # a network with its own heating and cooling (KROME networks)
                temperature_rate = reaction_network.temperature_derivative(
                    abundances, temperature_kelvin, adiabatic_index, cosmic_ray_rate, fuv_field
                )
            else:
                temperature_rate = temperature_derivative(
                    abundances,
                    temperature_kelvin,
                    adiabatic_index,
                    cosmic_ray_rate,
                    fuv_field,
                    dust_to_gas_ratio,
                    hydrogen_molecule_formation_rate_coefficient,
                    hydrogen_index,
                    molecular_hydrogen_index,
                    electron_index,
                    atomic_oxygen_index,
                    ionized_hydrogen_index,
                    helium_index,
                    ionized_carbon_index,
                    co_cooling,
                    carbon_monoxide_index,
                    co_cooling_table,
                    co_cooling_bounds,
                )
            return jnp.concatenate(
                [abundance_derivative, jnp.reshape(temperature_rate, (1,))]
            )

        initial_state = jnp.concatenate(
            [cell_abundances, jnp.reshape(cell_temperature_kelvin, (1,))]
        )
    else:
        # Temperature is a fixed parameter of the reaction rates for this step.
        def vector_field(time, abundances, args):
            return chemistry_derivative(time, abundances, cell_temperature_kelvin)

        initial_state = cell_abundances

    solver_arguments = None
    if radiation_scale is not None:
        if not thermochemistry:
            raise NotImplementedError("a radiation field per cell needs thermochemistry=True")
        # the right-hand side with the factor of the cell as its argument
        vector_field = make_vector_field(
            reaction_network, rate_modifier_a, rate_modifier_b, cosmic_ray_rate, fuv_field, visual_extinction,
            thermochemistry, adiabatic_index, dust_to_gas_ratio, hydrogen_molecule_formation_rate_coefficient,
            hydrogen_index, molecular_hydrogen_index, electron_index, atomic_oxygen_index, ionized_hydrogen_index,
            helium_index, ionized_carbon_index, co_cooling, carbon_monoxide_index, co_cooling_table, co_cooling_bounds,
        )
        solver_arguments = jnp.reshape(radiation_scale, (1,))

    ode_term = dx.ODETerm(vector_field)

    solution = dx.diffeqsolve(
        ode_term,
        solver,
        t0=0.0,
        t1=time_step_seconds,
        dt0=jnp.minimum(1e-6, time_step_seconds * 1e-3),
        y0=initial_state,
        args=solver_arguments,
        stepsize_controller=dx.PIDController(
            rtol=relative_tolerance,
            atol=absolute_tolerance,
        ),
        saveat=dx.SaveAt(t1=True),
        max_steps=max_steps,
        # Do not raise when a cell exhausts ``max_steps``: the guard below keeps
        # that cell's pre-step state. With the default ``throw=True`` a single
        # stiff cell aborts the whole run (seen in the hybrid run of 2026-10-06,
        # where the T >= 300 K cells of the corrected network hit 512 steps).
        throw=False,
    )

    # Only the end state matters for an operator-split sub-step. Guard against a
    # cell whose stiff solve did not converge (e.g. hit ``max_steps`` on a
    # pathological, strongly-compressed cell): Diffrax then returns a non-success
    # result and its final value can be non-finite. Rather than let one such cell
    # poison the whole vmapped grid with a NaN, keep that cell's pre-reaction
    # state for this operator-split sub-step (it reacts again next step). The
    # element-wise finite check is a final backstop.
    final_state = solution.ys[-1]
    solve_succeeded = solution.result == dx.RESULTS.successful
    finite = jnp.isfinite(final_state)
    final_state = jnp.where(solve_succeeded, final_state, initial_state)
    final_state = jnp.where(finite, final_state, initial_state)
    if return_success:
        # ``ChemistryConfig.count_unfinished_cells``: did this cell reach the end of its step?
        return final_state, solve_succeeded & jnp.all(finite)
    return final_state


def _emulator_activation(name):
    """The hidden-layer activation by its (lower-case) PyTorch name.

    ``gelu`` is the exact erf form, as ``torch.nn.GELU()`` (JAX's default is the
    tanh approximation, which differs at the 1e-3 level).
    """
    return {
        "softplus": jax.nn.softplus,
        "gelu": lambda x: jax.nn.gelu(x, approximate=False),
        "silu": jax.nn.silu,
        "relu": jax.nn.relu,
        "tanh": jnp.tanh,
    }[name]


def _dense_stack(features, weights, biases, activation):
    """``act(W h + b)`` through all but the last layer, which is linear.

    Every layer runs in the precision of its own weights (the activations are
    cast to it; a no-op when the precisions agree), so a stack may keep its first
    and last layer in double precision and its hidden layers in single precision
    (``attach_emulator(network_dtype="mixed")``).
    """
    hidden = features
    for weight, bias in zip(weights[:-1], biases[:-1]):
        hidden = activation(weight @ jnp.asarray(hidden, dtype=weight.dtype) + bias)
    return weights[-1] @ jnp.asarray(hidden, dtype=weights[-1].dtype) + biases[-1]


def _emulator_network(state, tau, parameter, chemistry_config, chemistry_params):
    """Evaluate the emulator on one cell's standardised inputs.

    Args:
        state: Standardised ``[log10 x_i, log10 T]`` (``n_quantities``).
        tau: Index fraction of the elapsed time on the model's time grid (scalar).
        parameter: Standardised ``log10 n_H`` (scalar), or the standardised
            parameters of a model with more than one (``log10 n_H`` and
            ``log10 J / J_0``, shape ``(2,)``).

    Returns:
        The network output in standardised units, before the residual skip:
        ``n_quantities`` numbers, or twice as many for the relax form (the
        values, then the logits of the fractions).

    ``fcnn``: one dense stack on ``concat(state, tau, parameter)`` (the CODES
    ``FullyConnected`` input layout).

    ``multionet``: the branch net on ``concat(state, parameter)`` and the trunk net
    on ``tau`` each emit ``output_factor * n_quantities`` values, which are split
    into ``n_quantities`` contiguous chunks (any remainder goes one-per-chunk to the
    first chunks, as CODES does) and dotted chunk by chunk. The fixed parameter is
    fed to the branch net (CODES ``params_branch=True``, the only layout exported).

    The network is evaluated in the precision of its stored weights
    (``attach_emulator(network_dtype=...)``): the inputs are cast to it here and
    the output back to the precision of ``state``, so the skip and everything
    around the network stay in the precision of the state. With float64 weights
    (the default) both casts are no-ops. On Ampere and later GPUs JAX runs
    single-precision products on the TF32 tensor cores (about 11 significant
    bits per product); exact single precision is obtained by tracing under
    ``jax.default_matmul_precision("highest")``.
    """
    p = chemistry_params
    activation = _emulator_activation(chemistry_config.emulator_activation)
    state_dtype = state.dtype
    network_dtype = p.emulator_weights[0].dtype
    state = jnp.asarray(state, dtype=network_dtype)
    tau = jnp.reshape(jnp.asarray(tau, dtype=network_dtype), (1,))
    parameter = jnp.reshape(jnp.asarray(parameter, dtype=network_dtype), (-1,))
    if chemistry_config.emulator_architecture == "fcnn":
        features = jnp.concatenate([state, tau, parameter])
        output = _dense_stack(features, p.emulator_weights, p.emulator_biases, activation)
        return jnp.asarray(output, dtype=state_dtype)
    if chemistry_config.emulator_architecture == "multionet":
        branch = _dense_stack(
            jnp.concatenate([state, parameter]), p.emulator_weights, p.emulator_biases, activation
        )
        trunk = _dense_stack(tau, p.emulator_trunk_weights, p.emulator_trunk_biases, activation)
        n_quantities = state.shape[0]
        total = branch.shape[0]
        base, remainder = divmod(total, n_quantities)  # static: shapes are known at trace time
        sizes = [base + 1 if i < remainder else base for i in range(n_quantities)]
        bounds = [0]
        for size in sizes:
            bounds.append(bounds[-1] + size)
        output = jnp.stack(
            [jnp.dot(branch[lo:hi], trunk[lo:hi]) for lo, hi in zip(bounds[:-1], bounds[1:])]
        )
        return jnp.asarray(output, dtype=state_dtype)
    raise ValueError(f"unknown emulator architecture {chemistry_config.emulator_architecture!r}")


def _emulator_transform_dtype(chemistry_params):
    """The precision of the emulator's transforms: that of its network.

    A network stored in single precision resolves its inputs and its output to
    seven digits, so the logarithms in front of it and the exponential behind
    it are taken in single precision too (half the memory traffic of a pass
    over the grid, and cheaper functions). The state itself stays in double
    precision: it is multiplied by the factor the network returns, and a
    factor of exactly one leaves it bit for bit. With any layer in double
    precision (``attach_emulator(network_dtype="float64")`` or ``"mixed"``)
    everything is in double precision.
    """
    layers = tuple(chemistry_params.emulator_weights) + tuple(chemistry_params.emulator_trunk_weights)
    if layers and all(layer.dtype == jnp.float32 for layer in layers):
        return jnp.float32
    return jnp.float64


def _inside_emulator_domain(hydrogen_nuclei, temperature_kelvin, radiation_scale, chemistry_config, chemistry_params):
    """Whether a cell lies in the range of states the emulator was trained on.

    The range is that of log10 n_H and log10 T of the training set
    (``emulator_domain_log_nh``, ``emulator_domain_log_t``), widened by
    ``chemistry_config.emulator_domain_margin_dex``; for a model that takes the
    radiation field of the cell also that of log10 J / J_0
    (``emulator_domain_log_field``). Without a stored range, or with a negative
    margin, every cell is inside.

    The bounds are turned into densities, temperatures and fields once, so a
    cell costs comparisons and no logarithm. The emulator (which leaves a cell
    outside the range unchanged) and the gate of the hybrid (which hands such
    a cell to the solver) both ask this function with the same numbers, so
    they cannot disagree about a cell on the edge.

    Args:
        hydrogen_nuclei: The hydrogen nuclei [cm^-3] of the cell.
        temperature_kelvin: Its temperature [K].
        radiation_scale: Its radiation field J / J_0, or ``None``.
        chemistry_config: The static configuration (the margin).
        chemistry_params: The emulator leaves (the ranges).

    Returns:
        A boolean of the shape of the inputs.
    """
    p = chemistry_params
    margin = chemistry_config.emulator_domain_margin_dex
    inside = jnp.ones(jnp.shape(hydrogen_nuclei), dtype=bool)
    if margin < 0:
        return inside
    if p.emulator_domain_log_nh.shape[0] == 2 and p.emulator_domain_log_t.shape[0] == 2:
        inside = (
            (hydrogen_nuclei >= 10.0 ** (p.emulator_domain_log_nh[0] - margin))
            & (hydrogen_nuclei <= 10.0 ** (p.emulator_domain_log_nh[1] + margin))
            & (temperature_kelvin >= 10.0 ** (p.emulator_domain_log_t[0] - margin))
            & (temperature_kelvin <= 10.0 ** (p.emulator_domain_log_t[1] + margin))
        )
    if radiation_scale is not None and p.emulator_domain_log_field.shape[0] == 2:
        field = jnp.maximum(radiation_scale, 1e-30)
        inside = (
            inside
            & (field >= 10.0 ** (p.emulator_domain_log_field[0] - margin))
            & (field <= 10.0 ** (p.emulator_domain_log_field[1] + margin))
        )
    return inside


def _emulate_single_cell_with(
    cell_abundances,
    cell_temperature_kelvin,
    time_step_seconds,
    chemistry_config,
    chemistry_params,
    radiation_scale=None,
):
    """Advance one cell with the neural emulator instead of the stiff solve.

    Mirrors the operator the emulator was trained on (a CODES ``FullyConnected`` /
    ``FullyConnectedResidual`` or ``MultiONet`` / ``MultiONetResidual`` surrogate):
    the input is the standardised ``[log10 x_i, log10 T]`` with
    ``x_i = n_i / n_H,nuclei``, the index fraction of the elapsed time on the
    model's time grid, and the standardised ``log10 n_H``; the output is the
    standardised ``[log10 x_i(t), log10 T(t)]`` (added to the input for the
    residual variants). See ``_emulator_network`` for the two architectures.

    A model trained for a run with a radiation field per cell
    (``chemistry_config.emulator_field_parameter``) takes the standardised
    ``log10 J / J_0`` of the cell as a second parameter. With the relax form
    (``chemistry_config.emulator_relax``) the network returns a value and the
    logit of a fraction per quantity, and the standardised quantity moves by
    that fraction of the way from its input to the value. With an abundance
    floor (``chemistry_config.emulator_abundance_floor``) the abundances per
    hydrogen nucleus are raised to it on the way in and on the way out, as in
    the training of such a model.

    Whatever the form, what the network says is a change of log10 of every
    quantity, and it is applied as the factor ``10^change`` on the state the
    cell came with. The logarithms the network reads and that factor are taken
    in the precision of the network (``_emulator_transform_dtype``); the state
    stays in its own precision.

    Afterwards, optionally, the H-bearing species are rescaled to the cell's
    hydrogen-nuclei budget (which the hydro conserves and the emulator does not
    know about) and the electrons are reset to charge neutrality.

    Args:
        cell_abundances: Species number densities [cm^-3].
        cell_temperature_kelvin: Gas temperature [K].
        time_step_seconds: Elapsed time [s] (the hydro step).
        chemistry_config: Static configuration (activation, residual flag, roles).
        chemistry_params: The emulator leaves (weights, standardisation, grid).
        radiation_scale: The radiation field J / J_0 of the cell, for a model
            that takes it; ``None`` otherwise.

    Returns:
        ``concat(abundances [cm^-3], T [K])`` as ``_advance_single_cell`` with
        thermochemistry does.
    """
    p = chemistry_params
    hydrogen_atoms = p.emulator_hydrogen_atoms
    hydrogen_nuclei = jnp.maximum(jnp.dot(hydrogen_atoms, cell_abundances), 1e-30)
    abundance_floor = chemistry_config.emulator_abundance_floor
    number_of_species = cell_abundances.shape[0]

    # -------------------------------------------------------------
    # =============== ↓ What the network is given ↓ ===============
    # -------------------------------------------------------------

    # The state the step starts from: the abundances raised to the floor of
    # the model, the temperature inside the range of the fits. The network
    # returns the factor by which each of them changes, so they are kept as
    # they are, in the precision of the state, and only what the network
    # reads is taken to logarithms, in the precision of the network.
    start_abundances = jnp.maximum(
        cell_abundances, (abundance_floor if abundance_floor > 0 else 1e-30) * hydrogen_nuclei
    )
    start_temperature = jnp.clip(cell_temperature_kelvin, 1.0, 1e9)
    transform_dtype = _emulator_transform_dtype(p)
    input_mean = jnp.asarray(p.emulator_input_mean, dtype=transform_dtype)
    input_std = jnp.asarray(p.emulator_input_std, dtype=transform_dtype)
    state = jnp.log10(
        jnp.concatenate(
            [start_abundances / hydrogen_nuclei, jnp.reshape(start_temperature, (1,))]
        ).astype(transform_dtype)
    )
    standardised = (state - input_mean) / input_std
    # Keep the network inside the range it was trained on; the change it returns
    # is still applied to the TRUE (unclipped) state, so this only bounds the correction.
    clip = chemistry_config.emulator_input_clip_sigma
    network_input = jnp.clip(standardised, -clip, clip) if clip > 0 else standardised

    grid = p.emulator_time_grid
    short_call_factor = None
    if chemistry_config.emulator_fit_calls_to_time_grid:
        # A call shorter than the first time of the grid is the call of that
        # first time, its change scaled below by the ratio of the two lengths.
        # (A call longer than the grid reaches this function already split into
        # passes that fit it, see ``update_chemistry``.)
        short_call_factor = jnp.minimum(time_step_seconds / grid[1], 1.0)
        tau = jnp.interp(
            jnp.clip(time_step_seconds, grid[1], grid[-1]),
            grid,
            jnp.linspace(0.0, 1.0, grid.shape[0]),
        )
    else:
        tau = jnp.interp(
            jnp.clip(time_step_seconds, grid[0], grid[-1]),
            grid,
            jnp.linspace(0.0, 1.0, grid.shape[0]),
        )
    if chemistry_config.emulator_field_parameter:
        if radiation_scale is None:
            raise ValueError(
                "this emulator takes the radiation field of the cell as a parameter: "
                "the run needs ChemistryConfig.radiation_field_per_cell"
            )
        parameter = jnp.stack([hydrogen_nuclei, jnp.maximum(radiation_scale, 1e-30)])
    else:
        parameter = hydrogen_nuclei
    parameter = jnp.log10(parameter.astype(transform_dtype))
    parameter = (parameter - jnp.asarray(p.emulator_param_mean, dtype=transform_dtype)) / jnp.asarray(
        p.emulator_param_std, dtype=transform_dtype
    )
    parameter = jnp.clip(parameter, -clip, clip) if clip > 0 else parameter

    # -------------------------------------------------------------
    # =============== ↓ The change the network returns ↓ ==========
    # -------------------------------------------------------------

    output = _emulator_network(network_input, tau, parameter, chemistry_config, p)
    if chemistry_config.emulator_relax:
        # a value and the logit of a fraction per quantity: the quantity moves
        # by that fraction of the way from its TRUE (unclipped) input to the value
        number_of_quantities = standardised.shape[0]
        value, fraction_logit = output[:number_of_quantities], output[number_of_quantities:]
        change = (value - standardised) * jax.nn.sigmoid(fraction_logit)
    elif chemistry_config.emulator_residual:
        change = output
    else:
        change = output - standardised
    # from standardised units to dex
    change = change * input_std
    if short_call_factor is not None:
        change = change * jnp.asarray(short_call_factor, dtype=transform_dtype)
    # Cap the per-step change (dex). The stiff solve never moves a species by more
    # than ~0.2 dex or T by more than ~0.5 dex in one hydro step on this network,
    # so anything beyond is extrapolation error, not chemistry. (No cap: infinity.)
    cap_x = chemistry_config.emulator_max_log_change
    cap_t = chemistry_config.emulator_max_log_temperature_change
    if cap_x > 0 or cap_t > 0:
        cap = jnp.asarray(
            [cap_x if cap_x > 0 else math.inf] * number_of_species + [cap_t if cap_t > 0 else math.inf],
            dtype=transform_dtype,
        )
        change = jnp.clip(change, -cap, cap)

    # The factor 10^change on the state. Close to one it is taken as
    # 1 + expm1, which keeps a change far below the last digit of the
    # network's precision (a factor of exactly one returns the state bit for
    # bit); a large drop is taken as the exponential itself, which keeps the
    # digits of a factor far below one.
    exponent = change * jnp.asarray(math.log(10.0), dtype=transform_dtype)
    state_dtype = cell_abundances.dtype
    start = jnp.concatenate([start_abundances, jnp.reshape(start_temperature, (1,))])
    new_state = jnp.where(
        exponent < -0.5,
        start * jnp.exp(exponent).astype(state_dtype),
        start + start * jnp.expm1(exponent).astype(state_dtype),
    )
    new_abundances = new_state[:-1]
    new_temperature = new_state[-1]

    # -------------------------------------------------------------
    # =============== ↓ Elements, charge, floor, guards ↓ =========
    # -------------------------------------------------------------

    if chemistry_config.emulator_project_conservation:
        # Elements: rescale each element's species so the element's atoms sum to
        # the budget the cell entered with (the hydro conserves them, the emulator
        # does not know about them).
        element_matrix = p.emulator_element_matrix  # (species, elements)
        budgets = jnp.maximum(cell_abundances @ element_matrix, 1e-30)
        if chemistry_config.emulator_disjoint_elements:
            # No species holds two elements: the elements do not interact, and
            # one rescaling of all of them at once restores every budget.
            member = jnp.where(element_matrix > 0, 1.0, 0.0)
            scale = budgets / jnp.maximum(new_abundances @ element_matrix, 1e-30)
            # a species without an element (the electrons) keeps its value
            new_abundances = new_abundances * (member @ scale + (1.0 - jnp.sum(member, axis=1)))
        else:
            # Species sharing elements (CO, HCO+, ...) make the passes interact,
            # so sweep the elements twice; the residual non-conservation after
            # that is far below the emulator's own error.
            for _ in range(2):
                for element in range(element_matrix.shape[1]):
                    atoms = element_matrix[:, element]
                    predicted = jnp.maximum(jnp.dot(atoms, new_abundances), 1e-30)
                    scale = budgets[element] / predicted
                    new_abundances = jnp.where(atoms > 0, new_abundances * scale, new_abundances)
        # Charge: electrons balance the ions.
        electron = chemistry_config.electron_index
        if electron >= 0:
            is_electron = jnp.arange(number_of_species) == electron
            charges = jnp.where(is_electron, 0.0, p.emulator_charges)
            electrons = jnp.maximum(jnp.dot(charges, new_abundances), 1e-30)
            new_abundances = jnp.where(is_electron, electrons, new_abundances)

    if abundance_floor > 0:
        # what the network does not follow any further is carried at the floor
        new_abundances = jnp.maximum(new_abundances, abundance_floor * hydrogen_nuclei)

    # Training-domain guard: outside the (n_H, T) range the emulator was trained on
    # (plus a margin) the network extrapolates, and an extrapolating emulator has
    # been seen to heat density-floor void cells to >1e5 K within one segment and
    # take the whole grid down through the gravity solve. Such cells keep their
    # pre-reaction state; they are voids of negligible mass whose chemistry is
    # frozen anyway on the hydro time scale. (In the hybrid with
    # ``stiff_outside_domain`` the solver takes them instead.)
    margin = chemistry_config.emulator_domain_margin_dex
    if margin >= 0 and p.emulator_domain_log_nh.shape[0] == 2 and p.emulator_domain_log_t.shape[0] == 2:
        inside = _inside_emulator_domain(
            hydrogen_nuclei,
            start_temperature,
            radiation_scale if chemistry_config.emulator_field_parameter else None,
            chemistry_config,
            p,
        )
        new_abundances = jnp.where(inside, new_abundances, cell_abundances)
        new_temperature = jnp.where(inside, new_temperature, cell_temperature_kelvin)

    new_abundances = jnp.where(jnp.isfinite(new_abundances), new_abundances, cell_abundances)
    new_temperature = jnp.where(jnp.isfinite(new_temperature), new_temperature, cell_temperature_kelvin)
    return jnp.concatenate([new_abundances, jnp.reshape(new_temperature, (1,))])


def _emulate_single_cell(
    cell_abundances,
    cell_temperature_kelvin,
    time_step_seconds,
    chemistry_config,
    chemistry_params,
    radiation_scale=None,
):
    """Advance one cell with the emulator, choosing the net by the cell's density.

    With ``chemistry_config.emulator_dense_threshold_cgs`` <= 0 this is exactly
    ``_emulate_single_cell_with`` on the main leaves. Otherwise the cell is also
    advanced by the dense-gas leaves (``emulator_dense_*``, own architecture,
    activation, residual flag, standardisation, time grid and training domain) and the
    result of the net matching the cell's hydrogen-nuclei density is kept. Both
    nets run for every cell (a per-cell ``where``, which vmaps and shards like
    everything else in the reaction step); the emulator is cheap next to the hydro.
    ``radiation_scale`` is the radiation field J / J_0 of the cell for models
    that take it (``chemistry_config.emulator_field_parameter``).
    """
    diffuse = _emulate_single_cell_with(
        cell_abundances,
        cell_temperature_kelvin,
        time_step_seconds,
        chemistry_config,
        chemistry_params,
        radiation_scale=radiation_scale,
    )
    threshold = chemistry_config.emulator_dense_threshold_cgs
    if threshold <= 0:
        return diffuse
    p = chemistry_params
    dense_params = p._replace(
        emulator_weights=p.emulator_dense_weights,
        emulator_biases=p.emulator_dense_biases,
        emulator_trunk_weights=p.emulator_dense_trunk_weights,
        emulator_trunk_biases=p.emulator_dense_trunk_biases,
        emulator_input_mean=p.emulator_dense_input_mean,
        emulator_input_std=p.emulator_dense_input_std,
        emulator_param_mean=p.emulator_dense_param_mean,
        emulator_param_std=p.emulator_dense_param_std,
        emulator_time_grid=p.emulator_dense_time_grid,
        emulator_domain_log_nh=p.emulator_dense_domain_log_nh,
        emulator_domain_log_t=p.emulator_dense_domain_log_t,
    )
    dense_config = chemistry_config._replace(
        emulator_architecture=chemistry_config.emulator_dense_architecture,
        emulator_activation=chemistry_config.emulator_dense_activation,
        emulator_residual=chemistry_config.emulator_dense_residual,
    )
    dense = _emulate_single_cell_with(
        cell_abundances,
        cell_temperature_kelvin,
        time_step_seconds,
        dense_config,
        dense_params,
        radiation_scale=radiation_scale,
    )
    hydrogen_nuclei = jnp.dot(p.emulator_hydrogen_atoms, cell_abundances)
    return jnp.where(hydrogen_nuclei >= threshold, dense, diffuse)


#: Upper end [K] of the temperature the reaction is given (the rate expressions
#: are not fitted beyond it).
MAXIMUM_TEMPERATURE_KELVIN = 1.0e9


def _particle_density(species_code_units):
    """The particles the network carries per code number-density unit: the sum of
    the species, negative abundances (noise of the solver) not counted."""
    return jnp.maximum(
        jnp.sum(jnp.maximum(species_code_units, 0.0), axis=0),
        jnp.finfo(species_code_units.dtype).tiny,
    )


def _kernel_cost_key(species_per_cell, temperature_per_cell, step_per_cell):
    """
    A key that orders cells by gas phase, for the launch of the per-cell kernel.

    How many solver steps a cell needs is set by its time scales, which go with
    the density first (reaction and cooling times are inversely proportional to
    it) and with the temperature second. The key is the particle density in
    bins of a quarter dex, and within a bin the temperature: the integer part
    is the bin, the fraction the temperature between 1 K and 1e10 K. Cells with
    a zero step (not reacted in this call) do no work and go last.

    Args:
        species_per_cell: Species number densities [cm^-3], shape ``[cells, species]``.
        temperature_per_cell: Temperatures [K], shape ``[cells]``.
        step_per_cell: The step of every cell, shape ``[cells]``.

    Returns:
        The key, shape ``[cells]``; ascending order groups similar cells.
    """
    particles = jnp.maximum(jnp.sum(jnp.maximum(species_per_cell, 0.0), axis=1), 1e-300)
    density_bin = jnp.floor(4.0 * jnp.log10(particles))
    temperature_fraction = jnp.clip(
        jnp.log10(jnp.maximum(temperature_per_cell, 1.0)) / 10.0, 0.0, 0.999
    )
    return jnp.where(step_per_cell > 0.0, density_bin + temperature_fraction, jnp.inf)


def _solve_gated_cells(
    reacted_per_cell,
    species_per_cell,
    temperature_per_cell,
    radiation_per_cell,
    time_step_seconds,
    chemistry_config,
    chemistry_params,
):
    """
    The solver part of the hybrid of emulator and solver: the per-cell kernel in the gated cells.

    The gated cells are those with at least
    ``chemistry_config.chemistry_subcycle_density_threshold_cgs`` hydrogen
    nuclei per cm^3 in their species (the gas the emulator follows least well,
    and a small share of the cells of a galaxy run) - with
    ``chemistry_config.stiff_temperature_ceiling_kelvin`` only those of them
    below that temperature - and, with
    ``chemistry_config.stiff_outside_domain``, those outside the range of states
    the emulator was trained on. They are gathered into a buffer of
    ``chemistry_config.stiff_core_capacity`` rows, integrated by the kernel from
    their state BEFORE the emulator, each with its own radiation field if the run
    has one per cell, and written over the emulator's result. The fixed size of
    the buffer keeps the gather traceable: the unused rows hold an index past
    the last cell, whose gather clips to the last cell and whose scatter is
    dropped; those rows are given a zero interval, which the kernel returns at
    once. Gated cells beyond the capacity keep the emulator's result, as does a
    cell whose kernel result is not finite.

    Args:
        reacted_per_cell: The result of the emulator, ``[cells, species + 1]``
            (species [cm^-3], then the temperature [K]).
        species_per_cell: The species before the reaction, ``[cells, species]``.
        temperature_per_cell: The temperature before the reaction, ``[cells]``.
        radiation_per_cell: The radiation field J / J_0 of every cell, or ``None``.
        time_step_seconds: The length of the reaction step [s].
        chemistry_config: The static configuration (gate, capacity, kernel).
        chemistry_params: The chemistry parameters (the emulator leaves).

    Returns:
        The states with the gated cells replaced, and the number of cells that
        count as unfinished: the gated cells whose kernel did not reach the
        end of the step or returned a non-finite state, and those that did not
        fit the capacity.
    """
    p = chemistry_params
    number_of_cells = species_per_cell.shape[0]
    capacity = int(chemistry_config.stiff_core_capacity)
    hydrogen_nuclei = jnp.maximum(jnp.dot(species_per_cell, p.emulator_hydrogen_atoms), 1e-30)

    gate_density = chemistry_config.chemistry_subcycle_density_threshold_cgs
    to_solver = hydrogen_nuclei >= gate_density if gate_density > 0 else jnp.zeros((number_of_cells,), dtype=bool)
    if chemistry_config.stiff_temperature_ceiling_kelvin > 0:
        # the hot dense cells stay with the emulator: they are few, and the kernel needs the most steps for them
        to_solver = to_solver & (temperature_per_cell < chemistry_config.stiff_temperature_ceiling_kelvin)
    if chemistry_config.stiff_outside_domain:
        # cells the domain guard of the emulator leaves unchanged (the same question, asked with the same numbers)
        to_solver = to_solver | ~_inside_emulator_domain(
            hydrogen_nuclei,
            jnp.clip(temperature_per_cell, 1.0, 1e9),
            radiation_per_cell if chemistry_config.emulator_field_parameter else None,
            chemistry_config,
            p,
        )

    # The gated cells in the order of the grid: the k-th of them is the first
    # cell at which the running count of gated cells reaches k, found by a
    # binary search per row of the buffer; a row beyond the count finds no such
    # cell and gets the index past the last one. These are the indices of
    # ``nonzero(size=capacity, fill_value=number_of_cells)``, which on a GPU
    # takes ten times as long on a grid of 256^2 x 512 cells.
    gated_so_far = jnp.cumsum(to_solver, dtype=jnp.int32)
    gathered = jnp.searchsorted(
        gated_so_far,
        jnp.arange(1, capacity + 1, dtype=jnp.int32),
        side="left",
    )
    filled = gathered < number_of_cells
    state = jnp.concatenate([species_per_cell[gathered], temperature_per_cell[gathered][:, None]], axis=1)
    step = jnp.where(filled, time_step_seconds, 0.0).astype(state.dtype)
    kernel_arguments = () if radiation_per_cell is None else (radiation_per_cell[gathered],)
    if chemistry_config.order_cells_for_kernel:
        # as for the kernel in every cell: neighbours in the launch should need about the same number of steps
        order = jnp.argsort(_kernel_cost_key(state[:, :-1], state[:, -1], step))
        gathered, filled, state, step = gathered[order], filled[order], state[order], step[order]
        kernel_arguments = tuple(argument[order] for argument in kernel_arguments)

    solved, trial_steps = chemistry_config.stiff_core_fn.with_steps(state, step, *kernel_arguments)
    finite = jnp.all(jnp.isfinite(solved), axis=1)
    solved = jnp.where(finite[:, None], solved, reacted_per_cell[gathered])
    reacted_per_cell = reacted_per_cell.at[gathered].set(solved.astype(reacted_per_cell.dtype), mode="drop")

    # Unfinished cells are counted where they are known, in the buffer, with no
    # array of the size of the grid: the slots whose kernel failed, and the
    # gated cells that found no slot (the cells are gathered in the order of
    # the grid, so those are the gated cells beyond the capacity).
    failed_in_buffer = jnp.sum(filled & ((jnp.asarray(trial_steps) < 0) | ~finite), dtype=jnp.int32)
    beyond_capacity = jnp.maximum(gated_so_far[-1] - capacity, 0)
    return reacted_per_cell, failed_in_buffer + beyond_capacity


def chemistry_code_temperature(
    primitive_state, registered_variables, chemistry_config, chemistry_params
):
    """
    The rescaled code temperature ``P / n`` that the chemistry reads from a state.

    With ``chemistry_config.temperature_from_species`` the particle density
    ``n`` is the sum of the species of the state; otherwise it is ``rho / mu``
    with the mean molecular weight of a fully ionised gas of the composition in
    ``chemistry_params``. Multiply by ``chemistry_params.temperature_unit_kelvin``
    for Kelvin (:func:`chemistry_temperature_kelvin`).
    """
    density = primitive_state[registered_variables.density_index]
    pressure = primitive_state[registered_variables.pressure_index]
    if chemistry_config.temperature_from_species:
        species_start = registered_variables.chemistry_species_index
        species_stop = species_start + registered_variables.num_chemical_species
        return pressure / _particle_density(primitive_state[species_start:species_stop])
    return get_temperature_from_pressure(
        density,
        pressure,
        chemistry_params.hydrogen_mass_fraction,
        chemistry_params.metal_mass_fraction,
    )


def chemistry_temperature_kelvin(
    primitive_state, registered_variables, chemistry_config, chemistry_params
):
    """The gas temperature [K] as the chemistry reads it from a state, before
    the clamp to the range of the rate expressions (for diagnostics and
    initial conditions; see :func:`chemistry_code_temperature`)."""
    return (
        chemistry_code_temperature(
            primitive_state, registered_variables, chemistry_config, chemistry_params
        )
        * chemistry_params.temperature_unit_kelvin
    )


@partial(jax.jit, static_argnames=("chemistry_config", "registered_variables"))
def update_chemistry(
    primitive_state: STATE_TYPE,
    registered_variables: RegisteredVariables,
    chemistry_config: ChemistryConfig,
    simulation_params: SimulationParams,
    time_step: float,
    accumulated_time_step=None,
    radiation_scale=None,
) -> STATE_TYPE:
    """React the chemical species of the primitive state for one time step.

    With ``accumulated_time_step`` given (chemistry sub-cycling with a density
    gate, see ``ChemistryConfig.chemistry_subcycle_density_threshold_cgs``) the
    step is per cell: cells at or above the density threshold advance by
    ``time_step`` (the hydro step), the others by ``accumulated_time_step`` (the
    hydro time since the last reaction, 0 on the steps where the clock is not
    due); cells with a zero step keep their state.

    Reads the species block and the local temperature, integrates the reaction
    network in every cell over ``time_step`` and writes the updated species
    densities back. When ``chemistry_config.thermochemistry`` is enabled the
    temperature is evolved alongside the species and the resulting pressure is
    written back into the energy field; otherwise the energy field is untouched.

    Args:
        primitive_state: The primitive state array.
        registered_variables: The registered variables (locate the species block).
        chemistry_config: The static chemistry configuration (network structure,
            species count, solver, thermochemistry flag, species-role indices).
        simulation_params: The simulation parameters (network leaves, unit
            factors, physical parameters, tolerances, gamma).
        time_step: The hydro time step, in code units.
        accumulated_time_step: The step of the cells below the density gate
            (see above); ``None`` without the gate.
        radiation_scale: The radiation field of every cell, shape of the grid,
            as a factor on the radiation of the parameters (J / J_0; see
            ``ChemistryConfig.radiation_field_per_cell``); ``None`` for the
            same radiation in every cell. With the per-cell kernel that kernel
            must have been built to take the factor
            (``attach_per_cell_kernel`` does that from the configuration).

    Returns:
        The primitive state with the species block advanced by one reaction step
        (and, with thermochemistry, the pressure updated by heating/cooling).
        With ``chemistry_config.count_unfinished_cells`` the pair ``(state,
        unfinished)``: the number of cells whose reaction did not reach the end
        of its step in this call (int32; see the option).
    """

    chemistry_params = simulation_params.chemistry_params
    count_unfinished = bool(chemistry_config.count_unfinished_cells)
    emulated = chemistry_config.solver == EMULATOR
    if count_unfinished and emulated and accumulated_time_step is not None:
        raise NotImplementedError(
            "count_unfinished_cells is implemented for the stiff solvers in every cell (per-cell kernel or Kvaerno5) "
            "and for the emulator without the density gate, not for the emulator on the sub-cycling clock"
        )
    if radiation_scale is not None and (
        accumulated_time_step is not None or not chemistry_config.thermochemistry
    ):
        raise NotImplementedError(
            "a radiation field per cell is implemented with thermochemistry and without the density gate "
            "(per-cell kernel, Kvaerno5, the emulator, or the hybrid of emulator and kernel)"
        )
    if emulated and chemistry_config.emulator_field_parameter != (radiation_scale is not None):
        raise ValueError(
            "the emulator and the run do not agree about the radiation field: a model that takes the field of the "
            "cell needs ChemistryConfig.radiation_field_per_cell, and a model that does not would ignore that field"
        )
    # the hybrid of emulator and solver without the clock: the solver in the cells at or above the gate density
    hybrid = emulated and accumulated_time_step is None and chemistry_config.stiff_core_capacity > 0
    if hybrid and (chemistry_config.stiff_core_fn is None or not chemistry_config.thermochemistry):
        raise ValueError(
            "the hybrid of emulator and solver without the sub-cycling clock uses the per-cell kernel for its "
            "gated cells: attach it (attach_per_cell_kernel) before the emulator, with thermochemistry"
        )

    # -------------------------------------------------------------
    # =============== ↓ Pick the reaction network and solver ↓ ====
    # -------------------------------------------------------------

    # The network rides in the (dynamic) parameters rather than the static
    # configuration, because a carbox ``JNetwork`` holds a Python list of
    # reactions and so is not hashable.
    reaction_network = chemistry_params.network

    if chemistry_config.solver == EMULATOR and chemistry_config.stiff_core_capacity <= 0:
        solver = None  # no ODE solve: the neural emulator replaces it
    elif chemistry_config.solver == KVAERNO5 or chemistry_config.solver == EMULATOR:
        # the stiff-core hybrid needs the stiff solver next to the emulator
        import diffrax as dx

        from ._sharding_compat import ensure_lineax_sharding_compatibility

        ensure_lineax_sharding_compatibility()
        solver = dx.Kvaerno5()
        if getattr(reaction_network, "newton_root_finder", False):
            # The default chord iteration of the implicit stages (one Jacobian per step) does not converge for a
            # network whose ionised gas sits at equilibrium, and the solve stalls; Newton, with a Jacobian per
            # iteration, does. The tolerances are those of the step-size controller, as for the default.
            import optimistix as optx

            solver = dx.Kvaerno5(root_finder=dx.with_stepsize_controller_tols(optx.Newton)())
    else:
        raise ValueError(
            f"Unsupported chemistry solver tag: {chemistry_config.solver}"
        )

    # -------------------------------------------------------------
    # =============== ↑ Pick the reaction network and solver ↑ ====
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # =============== ↓ Cross into CGS units ↓ ====================
    # -------------------------------------------------------------

    density = primitive_state[registered_variables.density_index]

    # The pressure-to-temperature relation returns the rescaled code temperature
    # (from the particles of the network with ``temperature_from_species``, else
    # from a fixed mean molecular weight); scale it into Kelvin for the rate
    # expressions.
    code_temperature = chemistry_code_temperature(
        primitive_state, registered_variables, chemistry_config, chemistry_params
    )
    temperature_kelvin = code_temperature * chemistry_params.temperature_unit_kelvin

    # Clamp the temperature that seeds the stiff solve to a physical range. In a
    # run with extreme density contrast a floored/shocked cell can yield a
    # non-physical P/rho (hence T); starting the solver from a sane value keeps
    # the reaction network well-posed (the thermochemistry rate expressions apply
    # their own internal clamp too).
    read_temperature_kelvin = temperature_kelvin
    temperature_kelvin = jnp.clip(
        temperature_kelvin, chemistry_params.floor_temperature, MAXIMUM_TEMPERATURE_KELVIN
    )

    time_step_seconds = time_step * chemistry_params.time_unit_seconds
    gated = accumulated_time_step is not None
    if gated:
        hydrogen_nuclei_density = (
            density
            * chemistry_params.number_density_unit_cgs
            * chemistry_params.hydrogen_mass_fraction
        )
        dense = hydrogen_nuclei_density >= chemistry_config.chemistry_subcycle_density_threshold_cgs
        if chemistry_config.chemistry_subcycle_temperature_threshold_kelvin > 0:
            dense = dense | (
                temperature_kelvin
                >= chemistry_config.chemistry_subcycle_temperature_threshold_kelvin
            )
        time_step_per_cell = jnp.where(dense, time_step, accumulated_time_step)
        cell_active = time_step_per_cell > 0.0
        time_step_seconds_per_cell = time_step_per_cell * chemistry_params.time_unit_seconds

    # The species block holds code-unit number densities; the network works in
    # absolute number densities [cm^-3].
    species_start = registered_variables.chemistry_species_index
    number_of_species = registered_variables.num_chemical_species
    species_code_units = primitive_state[
        species_start : species_start + number_of_species
    ]
    species_number_densities = (
        species_code_units * chemistry_params.number_density_unit_cgs
    )

    # -------------------------------------------------------------
    # =============== ↑ Cross into CGS units ↑ ====================
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # =============== ↓ React every cell (vmapped) ↓ ==============
    # -------------------------------------------------------------

    # Flatten the spatial grid so each cell is one row: the species array goes
    # from ``(num_species, *grid)`` to ``(num_cells, num_species)`` and the
    # temperature from ``(*grid,)`` to ``(num_cells,)``.
    grid_shape = temperature_kelvin.shape
    number_of_cells = temperature_kelvin.size

    species_per_cell = species_number_densities.reshape(
        number_of_species, number_of_cells
    ).T
    temperature_per_cell = temperature_kelvin.reshape(number_of_cells)
    radiation_per_cell = None
    if radiation_scale is not None:
        radiation_per_cell = jnp.asarray(radiation_scale, dtype=species_per_cell.dtype).reshape(number_of_cells)

    # Bind everything that is shared across cells; vmap only over the per-cell
    # abundances and temperature.
    # With the density gate the step varies per cell and is vmapped over as a
    # third array; otherwise it is bound once (the original, bit-identical path).
    bound_step = {} if gated else {"time_step_seconds": time_step_seconds}
    emulator_passes = None
    if emulated and chemistry_config.emulator_fit_calls_to_time_grid:
        if gated:
            raise NotImplementedError(
                "emulator_fit_calls_to_time_grid is not implemented on the sub-cycling clock "
                "(use chemistry_call_splits there)"
            )
        # A step longer than the time grid of the emulator is taken in the fewest
        # equal passes that fit the grid (one pass for every step of a run the
        # emulator was trained for; the further passes follow the first below).
        emulator_passes = jnp.maximum(
            jnp.ceil(time_step_seconds / chemistry_params.emulator_time_grid[-1]), 1.0
        )
        bound_step = {"time_step_seconds": time_step_seconds / emulator_passes}
    stiff_kwargs = None
    if chemistry_config.solver == EMULATOR:
        react_one_cell = partial(
            _emulate_single_cell,
            chemistry_config=chemistry_config,
            chemistry_params=chemistry_params,
            **bound_step,
        )
    if chemistry_config.solver != EMULATOR or chemistry_config.stiff_core_capacity > 0:
        stiff_kwargs = dict(
            reaction_network=reaction_network,
            rate_modifier_a=chemistry_params.rate_modifier_a,
            rate_modifier_b=chemistry_params.rate_modifier_b,
            cosmic_ray_rate=chemistry_params.cosmic_ray_rate,
            fuv_field=chemistry_params.fuv_field,
            visual_extinction=chemistry_params.visual_extinction,
            absolute_tolerance=chemistry_params.atol,
            relative_tolerance=chemistry_params.rtol,
            solver=solver,
            max_steps=chemistry_config.max_steps,
            thermochemistry=chemistry_config.thermochemistry,
            adiabatic_index=simulation_params.gamma,
            dust_to_gas_ratio=chemistry_params.dust_to_gas_ratio,
            hydrogen_molecule_formation_rate_coefficient=(
                chemistry_params.hydrogen_molecule_formation_rate_coefficient
            ),
            hydrogen_index=chemistry_config.hydrogen_index,
            molecular_hydrogen_index=chemistry_config.molecular_hydrogen_index,
            electron_index=chemistry_config.electron_index,
            atomic_oxygen_index=chemistry_config.atomic_oxygen_index,
            ionized_hydrogen_index=chemistry_config.ionized_hydrogen_index,
            helium_index=chemistry_config.helium_index,
            ionized_carbon_index=chemistry_config.ionized_carbon_index,
            co_cooling=chemistry_config.co_cooling,
            carbon_monoxide_index=chemistry_config.carbon_monoxide_index,
            co_cooling_table=chemistry_params.co_cooling_table,
            co_cooling_bounds=chemistry_params.co_cooling_bounds,
        )
    if chemistry_config.solver != EMULATOR:
        react_one_cell = partial(
            _advance_single_cell, **bound_step, **stiff_kwargs, return_success=count_unfinished
        )
    # cells that did not reach the end of their step (count_unfinished_cells)
    unfinished_per_cell = None
    # At full grid resolution a single ``vmap`` over every cell materialises the
    # stiff solver's per-cell working set for the whole grid at once, which is
    # the memory bottleneck (the state itself is small). When a chunk size is
    # configured and smaller than the grid, react the grid in sequential chunks
    # via ``jax.lax.map``: it vmaps ``react_one_cell`` over ``batch_size`` cells
    # at a time (so a saturated chunk keeps full throughput) and scans over the
    # chunks (so only one chunk's working set is live). The per-cell solves are
    # independent, so this is numerically identical to the unchunked vmap and
    # only bounds peak memory.
    chunk_size = chemistry_config.reaction_chunk_size
    implicit_warp = (
        chemistry_config.solver != EMULATOR
        and chemistry_config.stiff_core_fn is not None
        and chemistry_config.thermochemistry
    )
    if implicit_warp:
        # Fused per-cell Rosenbrock23 Warp kernel in EVERY cell (one thread per
        # cell with its own adaptive steps; ``_warp_stiff.py``) in place of the
        # lockstep diffrax vmap: the implicit reference with the cost structure
        # of a per-cell solver (2026-11-06). With the density gate the step is
        # per cell, and a cell whose step is zero this call returns unchanged.
        step_cells = (
            time_step_seconds_per_cell.reshape(number_of_cells)
            if gated
            else jnp.full((number_of_cells,), time_step_seconds, dtype=species_per_cell.dtype)
        )
        splits = max(int(chemistry_config.chemistry_call_splits), 1)
        reacted_per_cell = jnp.concatenate(
            [species_per_cell, temperature_per_cell[:, None]], axis=1
        )
        # The threads of a GPU kernel run in groups of 32 neighbours that stay
        # together until the slowest of them is done, so one cell of a group
        # that needs many solver steps holds up the other 31. On a grid the
        # neighbours are a stretch of a column, and a column through a disk
        # puts a few slow cells next to many fast ones. Ordered by their gas
        # phase, the cells of a group need about the same number of steps. The
        # result of a cell does not depend on where it sits in the launch.
        order = None
        if chemistry_config.order_cells_for_kernel:
            order = jnp.argsort(
                _kernel_cost_key(species_per_cell, temperature_per_cell, step_cells)
            )
            reacted_per_cell = reacted_per_cell[order]
            step_cells = step_cells[order]
        # the radiation of every cell rides along as the per-cell parameter of the kernel
        kernel_arguments = ()
        if radiation_per_cell is not None:
            kernel_arguments = (radiation_per_cell if order is None else radiation_per_cell[order],)
        if count_unfinished:
            unfinished_per_cell = jnp.zeros((number_of_cells,), dtype=bool)
        for _ in range(splits):
            if count_unfinished:
                # the same launch as without the count; it also hands back the trial steps of every cell,
                # negative for a cell that did not reach the end of its interval
                proposed, steps = chemistry_config.stiff_core_fn.with_steps(
                    reacted_per_cell, step_cells / splits, *kernel_arguments
                )
            else:
                proposed = chemistry_config.stiff_core_fn(reacted_per_cell, step_cells / splits, *kernel_arguments)
            # like diffrax with throw=False: a cell that returned a non-finite
            # state keeps its pre-step state
            finite = jnp.all(jnp.isfinite(proposed), axis=1)
            reacted_per_cell = jnp.where(finite[:, None], proposed, reacted_per_cell)
            if count_unfinished:
                unfinished_per_cell = unfinished_per_cell | (jnp.asarray(steps) < 0) | ~finite
        if order is not None:
            # back to the order of the grid
            position = jnp.zeros_like(order).at[order].set(jnp.arange(number_of_cells, dtype=order.dtype))
            reacted_per_cell = reacted_per_cell[position]
            if count_unfinished:
                unfinished_per_cell = unfinished_per_cell[position]
    elif gated:
        splits = max(int(chemistry_config.chemistry_call_splits), 1)
        step_per_cell = time_step_seconds_per_cell.reshape(number_of_cells) / splits

        def react_all(species_rows, temperature_rows):
            if 0 < chunk_size < number_of_cells:
                return jax.lax.map(
                    lambda cell: react_one_cell(cell[0], cell[1], cell[2]),
                    (species_rows, temperature_rows, step_per_cell),
                    batch_size=chunk_size,
                )
            return jax.vmap(react_one_cell)(species_rows, temperature_rows, step_per_cell)

        reacted_per_cell = react_all(species_per_cell, temperature_per_cell)
        if count_unfinished:
            reacted_per_cell, finished = reacted_per_cell
            unfinished_per_cell = ~finished
        for _ in range(splits - 1):
            # Further passes start from the previous pass's abundances and (with
            # thermochemistry) temperature.
            next_temperature = (
                reacted_per_cell[:, number_of_species]
                if chemistry_config.thermochemistry else temperature_per_cell
            )
            reacted_per_cell = react_all(reacted_per_cell[:, :number_of_species], next_temperature)
            if count_unfinished:
                reacted_per_cell, finished = reacted_per_cell
                unfinished_per_cell = unfinished_per_cell | ~finished
        # Cells whose step is zero this call keep their pre-reaction state (the
        # emulator is not defined at a zero step; the stiff solve would be a no-op).
        active_per_cell = cell_active.reshape(number_of_cells)
        if count_unfinished:
            unfinished_per_cell = unfinished_per_cell & active_per_cell
        unreacted = jnp.concatenate(
            [species_per_cell, temperature_per_cell[:, None]], axis=1
        )[:, : reacted_per_cell.shape[1]]
        reacted_per_cell = jnp.where(active_per_cell[:, None], reacted_per_cell, unreacted)
        if chemistry_config.solver == EMULATOR and chemistry_config.stiff_core_capacity > 0:
            # Stiff-core hybrid: re-solve the dense cells with the stiff network. A
            # fixed-capacity gather keeps this jit-able: ``nonzero(size=K)`` pads
            # with an out-of-range index, whose gather clips to the last cell and
            # whose scatter is dropped, so padded slots never touch the state.
            capacity = int(chemistry_config.stiff_core_capacity)
            dense_flat = dense.reshape(number_of_cells)
            p_ = chemistry_params; margin_ = chemistry_config.emulator_domain_margin_dex
            if (chemistry_config.stiff_outside_domain and margin_ >= 0
                    and p_.emulator_domain_log_nh.shape[0] == 2 and p_.emulator_domain_log_t.shape[0] == 2):
                # cells the emulator's domain guard would freeze: solve them stiffly instead
                log_nh_ = jnp.log10(jnp.maximum(jnp.dot(species_per_cell, p_.emulator_hydrogen_atoms), 1e-30))
                log_t_ = jnp.log10(jnp.maximum(temperature_per_cell, 1e-30))
                inside_ = ((log_nh_ >= p_.emulator_domain_log_nh[0] - margin_) & (log_nh_ <= p_.emulator_domain_log_nh[1] + margin_)
                           & (log_t_ >= p_.emulator_domain_log_t[0] - margin_) & (log_t_ <= p_.emulator_domain_log_t[1] + margin_))
                dense_flat = dense_flat | (~inside_ & active_per_cell)
            core_index = jnp.nonzero(dense_flat, size=capacity, fill_value=number_of_cells)[0]
            react_core = partial(_advance_single_cell, **stiff_kwargs)
            core_cells = (
                species_per_cell[core_index],
                temperature_per_cell[core_index],
                time_step_seconds_per_cell.reshape(number_of_cells)[core_index],
            )
            if chemistry_config.stiff_core_fn is not None and chemistry_config.thermochemistry:
                # fused per-cell Rosenbrock23 Warp kernel (one thread per cell, own adaptive steps; _warp_stiff.py):
                # state [capacity, n_species + 1] = abundances [cm^-3] with T [K] last, per-cell step length in s
                core_state = jnp.concatenate([core_cells[0], core_cells[1][:, None]], axis=1)
                core_reacted = chemistry_config.stiff_core_fn(core_state, core_cells[2])
                # like diffrax with throw=False: a cell that returned a non-finite state keeps its emulator result
                finite = jnp.all(jnp.isfinite(core_reacted), axis=1)
                core_reacted = jnp.where(finite[:, None], core_reacted, reacted_per_cell[core_index])
            else:
                core_batch = chunk_size if 0 < chunk_size < capacity else capacity
                core_reacted = jax.lax.map(
                    lambda cell: react_core(cell[0], cell[1], cell[2]), core_cells, batch_size=core_batch
                )
            reacted_per_cell = reacted_per_cell.at[core_index].set(core_reacted, mode="drop")
    elif radiation_per_cell is not None:
        # Kvaerno5 or the emulator in every cell, each with its own radiation
        with_radiation = lambda species, temperature, radiation: react_one_cell(  # noqa: E731
            species, temperature, radiation_scale=radiation
        )
        if 0 < chunk_size < number_of_cells:
            reacted_per_cell = jax.lax.map(
                lambda cell: with_radiation(cell[0], cell[1], cell[2]),
                (species_per_cell, temperature_per_cell, radiation_per_cell),
                batch_size=chunk_size,
            )
        else:
            reacted_per_cell = jax.vmap(with_radiation)(species_per_cell, temperature_per_cell, radiation_per_cell)
    elif 0 < chunk_size < number_of_cells:
        reacted_per_cell = jax.lax.map(
            lambda cell: react_one_cell(cell[0], cell[1]),
            (species_per_cell, temperature_per_cell),
            batch_size=chunk_size,
        )
    else:
        reacted_per_cell = jax.vmap(react_one_cell)(
            species_per_cell,
            temperature_per_cell,
        )
    if emulator_passes is not None:

        def further_pass(_, states):
            """One more pass of the emulator over every cell, from the result of the pass before."""
            species_rows = states[:, :number_of_species]
            temperature_rows = states[:, number_of_species]
            if radiation_per_cell is None:
                rows = (species_rows, temperature_rows)
                react_row = lambda row: react_one_cell(row[0], row[1])  # noqa: E731
            else:
                rows = (species_rows, temperature_rows, radiation_per_cell)
                react_row = lambda row: react_one_cell(row[0], row[1], radiation_scale=row[2])  # noqa: E731
            if 0 < chunk_size < number_of_cells:
                return jax.lax.map(react_row, rows, batch_size=chunk_size)
            return jax.vmap(lambda *row: react_row(row))(*rows)

        reacted_per_cell = jax.lax.fori_loop(
            1, emulator_passes.astype(jnp.int32), further_pass, reacted_per_cell
        )
    # the number of unfinished cells, where a path counts them itself instead of marking them on the grid
    unfinished_count = None
    if emulated and count_unfinished and unfinished_per_cell is None:
        # an emulated cell always reaches the end of its step
        unfinished_count = jnp.zeros((), dtype=jnp.int32)
    if hybrid:
        reacted_per_cell, unfinished_in_solver = _solve_gated_cells(
            reacted_per_cell,
            species_per_cell,
            temperature_per_cell,
            radiation_per_cell,
            time_step_seconds,
            chemistry_config,
            chemistry_params,
        )
        if count_unfinished:
            unfinished_count = unfinished_in_solver
    if count_unfinished and unfinished_per_cell is None and unfinished_count is None:
        # the Kvaerno5 paths without the gate returned (states, finished)
        reacted_per_cell, finished = reacted_per_cell
        unfinished_per_cell = ~finished

    # -------------------------------------------------------------
    # =============== ↑ React every cell (vmapped) ↑ ==============
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # =============== ↓ Cross back and write the state ↓ ==========
    # -------------------------------------------------------------

    # The first ``number_of_species`` columns are the reacted abundances; with
    # thermochemistry a final column carries the evolved temperature (Kelvin).
    reacted_species_per_cell = reacted_per_cell[:, :number_of_species]

    # Undo the flatten and the CGS scaling, then write the species block back.
    reacted_species_number_densities = reacted_species_per_cell.T.reshape(
        number_of_species, *grid_shape
    )
    reacted_species_code_units = (
        reacted_species_number_densities / chemistry_params.number_density_unit_cgs
    )
    primitive_state = primitive_state.at[
        species_start : species_start + number_of_species
    ].set(reacted_species_code_units)

    # With thermochemistry, convert the evolved temperature back into a pressure
    # and write the energy field, mirroring the cooling module's round-trip.
    if chemistry_config.thermochemistry:
        reacted_temperature_kelvin = reacted_per_cell[:, number_of_species].reshape(
            grid_shape
        )

        # Cooling limiter: cap the fractional temperature change per operator-
        # split step to ``cooling_courant``. Applying the full stiff-cooling
        # temperature drop in one step makes the fixed-grid hydro (which then sees
        # the new pressure) go unstable when the cooling time is far below the CFL
        # step; limiting |dT|/T per step bounds the pressure change the hydro sees
        # and keeps the coupling stable, while the timestep stays at the (fast)
        # hydro CFL. A cell that wants to cool further simply does so over the next
        # few steps (it converges to the same equilibrium). This is the standard
        # remedy for stiff radiative cooling coupled to a grid scheme.
        maximum_fractional_change = chemistry_params.cooling_courant
        reacted_temperature_kelvin = jnp.clip(
            reacted_temperature_kelvin,
            temperature_kelvin * (1.0 - maximum_fractional_change),
            temperature_kelvin * (1.0 + maximum_fractional_change),
        )

        # Never let heating/cooling push the temperature below the floor.
        reacted_temperature_kelvin = jnp.maximum(
            reacted_temperature_kelvin,
            chemistry_params.floor_temperature,
        )

        # Kelvin -> rescaled code temperature (inverse of the read above), then
        # code temperature -> pressure via the shared equation of state.
        reacted_code_temperature = (
            reacted_temperature_kelvin / chemistry_params.temperature_unit_kelvin
        )
        if chemistry_config.temperature_from_species:
            # P = n T with the particles the reaction left: gas that recombined
            # at a given temperature has fewer of them, hence less pressure.
            new_pressure = _particle_density(reacted_species_code_units) * reacted_code_temperature
        else:
            new_pressure = get_pressure_from_temperature(
                density,
                reacted_code_temperature,
                chemistry_params.hydrogen_mass_fraction,
                chemistry_params.metal_mass_fraction,
            )
        if chemistry_config.temperature_from_species:
            # Gas hotter than the range of the rate expressions was reacted as
            # gas at the upper end of that range. Writing its pressure back at
            # that temperature would take its excess thermal energy away in one
            # step (the hottest cells of a wind cavity); it keeps the factor by
            # which it was hotter instead. Every other cell: unchanged.
            new_pressure = jnp.where(
                read_temperature_kelvin > MAXIMUM_TEMPERATURE_KELVIN,
                new_pressure * (read_temperature_kelvin / MAXIMUM_TEMPERATURE_KELVIN),
                new_pressure,
            )
        if chemistry_config.temperature_from_species:
            # A cell without particles (all its species are zero) has no
            # temperature: P / n is infinite on the way in and 0 x inf on the
            # way out. It keeps its pressure, and so does any cell whose new
            # pressure is not finite; one such cell turned a whole state into
            # NaN within a step (CGOLS, 2026-11-20). A sound state has none.
            old_pressure = primitive_state[registered_variables.pressure_index]
            has_particles = jnp.sum(jnp.maximum(species_code_units, 0.0), axis=0) > 0.0
            new_pressure = jnp.where(
                has_particles & jnp.isfinite(new_pressure), new_pressure, old_pressure
            )
        primitive_state = primitive_state.at[
            registered_variables.pressure_index
        ].set(new_pressure)

    # -------------------------------------------------------------
    # =============== ↑ Cross back and write the state ↑ ==========
    # -------------------------------------------------------------

    if count_unfinished:
        if unfinished_count is None:
            unfinished_count = jnp.sum(unfinished_per_cell, dtype=jnp.int32)
        return primitive_state, unfinished_count
    return primitive_state

