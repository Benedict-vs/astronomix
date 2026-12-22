"""
The reverse mode through a VL2 step with the PPM corrector on strong states (fork feature F12, ``port/PORT_SPEC.md``
task FV3).

The parabolic face values of a strong state overshoot to negative pressures, whose fluxes are not a number. The stage
discards them (the first-order flux correction replaces them; the faces between two ghost cells never reach the
interior), so the state and the forward-mode tangent are finite, but the reverse mode multiplies their zero cotangent
with undefined partial derivatives. ``_finite_volume/_discarded_faces.py`` evaluates the discarded fluxes on harmless
states in the derivative. The tests run in float64 except the last one; what does not hold in float32 is in the
docstring of ``_discarded_faces.py``.

* ``test_reverse_mode_equals_forward_mode``: one step from strong states (cold noise at Mach 1e4, jumps, near vacuum,
  strong rarefactions; from the initial state and from the state a few steps later) with PPM and PLM, the native
  stages and the fused Pallas stages (interpret mode), open, diode and periodic boundaries, in 1D and 3D: the gradient
  of a random linear loss is finite and gives the directional derivative of the forward mode to rounding, with respect
  to the state, the time step and gamma.
* ``test_forward_mode_equals_finite_differences``: both modes go through the same derivative rule, so this is the
  check of the rule itself: the forward mode against central finite differences, cell by cell, on the cold state,
  where the flux correction replaces faces.
* ``test_value_under_differentiation``: the step under differentiation has the value of the plain step bit for bit,
  evaluated operation by operation (compiled programs differ at round-off by XLA's fusion).
* ``test_reverse_mode_on_a_mesh_equals_forward_mode``: the same on four devices, split (1, 2, 2, 1).
* ``test_reverse_mode_of_other_stages``: GLM MHD (HLLD) and the HLL solver, whose own reverse mode is not finite at
  the faces they keep with a negative pressure, and hydrodynamics without the flux correction (only the faces between
  ghost cells are discarded).
* ``test_forward_mode_partials``: the flux with the partial derivatives of the forward mode on random face states,
  unphysical ones included: the value and the tangent are those of the solver, and its reverse mode is finite
  wherever the flux is; and HLLC never returns a finite flux whose reverse mode is not.
* ``test_reverse_mode_in_single_precision``: the gradient on the cold state in float32, finite in a periodic box and
  not with ghost cells.

    JAX_PLATFORMS=cpu python -m pytest -m "" pytests/port/test_vl2_ppm_reverse_mode.py

On the CPU the programs are compiled at XLA's optimisation level 0 (``_FAST_COMPILE``), on a GPU with JAX's default
options: at level 0 XLA (jax 0.10.1, H200) builds kernels for some of these derivatives, and for the same derivative
of clean upstream, that stop with ``CUDA_ERROR_MISALIGNED_ADDRESS`` or ``CUDA_ERROR_ILLEGAL_ADDRESS`` and take the
process's CUDA context with them; with the default options they run and agree with the CPU
(``port/gpu_diag/xla_level0_fault.py``).

The compilation of the derivatives of the 3D step takes up to a minute; those cases are marked slow (deselected by
default) and a row of cells (1D) runs instead.
"""

# general
import itertools
import os
import sys

# testing
import pytest

# jax
import jax
import jax.numpy as jnp

# numerics
import numpy as np

# astronomix constants
from astronomix import (
    FINITE_VOLUME,
    HLL,
    HLLC,
    HLLC_EINFELDT,
    HLLD,
    DONOR_CELL,
    NATIVE_JAX,
    OPEN_BOUNDARY,
    OPEN_BOUNDARY_DIODE,
    PALLAS,
    PERIODIC_BOUNDARY,
    PIECEWISE_LINEAR,
    PIECEWISE_PARABOLIC,
    VAN_LEER,
    VL2,
)
from astronomix.option_classes.simulation_config import (
    POSITIVITY_HARD_FLOOR,
    StaticFloatVector,
    StaticIntVector,
)

# astronomix containers
from astronomix import (
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    FVSolverConfig,
    PositivityConfig,
    SimulationConfig,
    SimulationParams,
)

# astronomix functions
from astronomix import (
    construct_primitive_state,
    finalize_config,
    get_registered_variables,
)
from astronomix._finite_volume._discarded_faces import (
    SOLVERS_WITH_LEAKING_REVERSE_MODE,
    _with_forward_mode_partials,
)
from astronomix._finite_volume._integrators import vl2_step
from astronomix._finite_volume._interface_frame import _interface_flux_from_states
from astronomix._finite_volume._stage import (
    _conserved_from_primitive,
    _flux_update,
    _update_ghost_cells,
    fv_stage,
)
from astronomix._finite_volume._stage_pallas import _fv_stage_pallas_supported
from astronomix._pallas_helpers import pallas_mesh_context
from astronomix.time_stepping._utils import _pad

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _ppm_cases as ppm_cases  # noqa: E402
from _backend_rule import on_cpu  # noqa: E402
from test_vl2_sharded_ghost_cells import _sharding, without_shardy  # noqa: E402, F401 (a fixture)

pytestmark = pytest.mark.x64

_BOUNDARIES = {"open": OPEN_BOUNDARY, "diode": OPEN_BOUNDARY_DIODE, "periodic": PERIODIC_BOUNDARY}
_BACKENDS = {
    "native": BackendConfig(backend=NATIVE_JAX),
    "pallas": BackendConfig(backend=PALLAS, pallas_interpret=True, pallas_block_shape=(4, 4, 8)),
}
_PALLAS_ROW_BLOCK = (8,)
_RECONSTRUCTIONS = {"ppm": PIECEWISE_PARABOLIC, "plm": PIECEWISE_LINEAR}

#: The cells per axis (periodic shards of 8 x 8 cells, ghost-cell shards of 11 x 11, which the wrapper extends).
NUM_CELLS = (16, 16, 8)

#: A row of cells (1D), whose derivatives compile in seconds.
ROW = (128,)

#: The steps after which the derivative of the next step is taken.
STEPS_BEFORE = (0, 3)

#: Rounding tolerance of the fluxes of a face.
ROUNDING = 1e-12

#: Largest difference between reverse and forward mode, relative to the sum of the magnitudes of the terms of the
#: contraction (the terms of the near-vacuum states cancel to a small sum). At Mach 1e4 rounding reaches 5e-12, with
#: PLM as well; the other states agree to 1e-15.
DERIVATIVE_ROUNDING = 1e-10

#: XLA:CPU spends minutes on the optimisation of these derivatives; the numerics differ at round-off only. For the CPU
#: only: on a GPU level 0 gives kernels that fault (see the module docstring).
_FAST_COMPILE = {"xla_backend_optimization_level": 0, "xla_llvm_disable_expensive_passes": True}


def _problem(
    boundary, backend, reconstruction, flux_correction=True, mhd=False, riemann_solver=HLLC, num_cells=NUM_CELLS
):
    """The finalized configuration, the registry and the parameters of a box (3D or 1D) with the strong states."""
    boundary_1d = BoundarySettings1D(_BOUNDARIES[boundary], _BOUNDARIES[boundary])
    backend_config = _BACKENDS[backend]
    if num_cells == ROW:
        grid = dict(
            dimensionality=1, box_size=num_cells[0] / 16.0, num_cells=num_cells[0], boundary_settings=boundary_1d
        )
        if backend == "pallas":
            backend_config = backend_config._replace(pallas_block_shape=_PALLAS_ROW_BLOCK)
    else:
        grid = dict(
            dimensionality=3,
            box_size=StaticFloatVector(*(cells / 16.0 for cells in num_cells)),
            num_cells=StaticIntVector(*num_cells),
            boundary_settings=BoundarySettings(boundary_1d, boundary_1d, boundary_1d),
        )
    config = SimulationConfig(
        **grid,
        solver_mode=FINITE_VOLUME,
        mhd=mhd,
        solver_config=FVSolverConfig(
            time_integrator=VL2,
            riemann_solver=riemann_solver,
            reconstruction=_RECONSTRUCTIONS[reconstruction],
            limiter=VAN_LEER,
            first_order_flux_correction=flux_correction,
        ),
        positivity_config=PositivityConfig(per_step_mode=POSITIVITY_HARD_FLOOR),
        backend_config=backend_config,
        progress_bar=False,
    )
    registered_variables = get_registered_variables(config)
    config = finalize_config(config, (registered_variables.num_vars, *num_cells))
    params = SimulationParams(
        gamma=ppm_cases.STRONG_GAMMA,
        minimum_density=ppm_cases.STRONG_DENSITY_FLOOR,
        minimum_pressure=ppm_cases.STRONG_PRESSURE_FLOOR,
    )
    return config, registered_variables, params


def _strong_state(name, config, registered_variables):
    """The primitive state (with ghost cells) of a strong state, in MHD with a sheared field, and its time step."""
    num_cells = ROW if config.dimensionality == 1 else NUM_CELLS
    states, time_steps = ppm_cases.strong_states((*num_cells, 1, 1)[:3])
    density, velocity, pressure = states[name]
    if config.dimensionality == 1:
        density, velocity, pressure = density[:, 0, 0], [velocity[0][:, 0, 0]], pressure[:, 0, 0]
    velocities = {f"velocity_{axis}": jnp.asarray(component) for axis, component in zip("xyz", velocity)}
    magnetic_fields = {}
    if config.mhd:
        x = (np.arange(NUM_CELLS[0]) + 0.5)[:, None, None] / NUM_CELLS[0]
        field_reverses = np.arange(NUM_CELLS[1])[:, None] >= NUM_CELLS[1] // 2
        magnetic_fields = {
            "magnetic_field_x": jnp.full(NUM_CELLS, 0.5),
            "magnetic_field_y": jnp.asarray(0.3 * np.sin(2.0 * np.pi * x) * np.ones(NUM_CELLS)),
            "magnetic_field_z": jnp.asarray(np.where(field_reverses, -0.4, 0.4) * np.ones(NUM_CELLS)),
        }
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=jnp.asarray(density),
        gas_pressure=jnp.asarray(pressure),
        **velocities,
        **magnetic_fields,
    )
    state = _pad(state, config) if config.num_ghost_cells else state
    return state, jnp.asarray(time_steps[name])


def _compiled(function, *arguments):
    """``function`` compiled for the arguments, on the CPU without XLA's expensive optimisation."""
    return jax.jit(function).lower(*arguments).compile(compiler_options=_FAST_COMPILE if on_cpu() else None)


def _check_reverse_against_forward(problem, state_names, steps_before=STEPS_BEFORE, sharding=None):
    """Compare the reverse with the forward mode of one step from the strong states, after ``steps_before`` steps."""
    config, registered_variables, params = problem

    def step(state, time_step, gamma):
        return vl2_step(state, time_step, gamma, config, params, None, registered_variables)

    def forward(inputs, tangents):
        return jax.jvp(step, inputs, tangents)

    def reverse(inputs, weights):
        new_state, pullback = jax.vjp(step, *inputs)
        return new_state, pullback(weights)

    rng = np.random.default_rng(17)
    mesh, spec = (None, None) if sharding is None else (sharding.mesh, sharding.spec)
    programs = None
    with pallas_mesh_context(mesh, spec):
        for name in state_names:
            state, time_step = _strong_state(name, config, registered_variables)
            gamma = jnp.asarray(params.gamma)
            weights = jnp.asarray(rng.normal(size=state.shape))
            state_tangent = jnp.asarray(rng.normal(size=state.shape)) * jnp.abs(state)
            if sharding is not None:
                state, weights, state_tangent = jax.device_put((state, weights, state_tangent), sharding)
            tangents = (state_tangent, 0.1 * time_step, 0.1 * gamma)
            if programs is None:
                inputs = (state, time_step, gamma)
                programs = (
                    _compiled(step, *inputs),
                    _compiled(forward, inputs, tangents),
                    _compiled(reverse, inputs, weights),
                )
            advance, forward_mode, reverse_mode = programs
            for num_steps in range(max(steps_before) + 1):
                inputs = (state, time_step, gamma)
                new_state = advance(*inputs)
                if num_steps in steps_before:
                    case = f"{name} after {num_steps} steps"
                    forward_state, new_tangent = forward_mode(inputs, tangents)
                    reverse_state, gradient = reverse_mode(inputs, weights)
                    assert np.all(np.isfinite(new_state)), case
                    assert np.all(np.isfinite(forward_state)) and np.all(np.isfinite(reverse_state)), case
                    assert np.all(np.isfinite(new_tangent)), case
                    not_finite = [int(np.sum(~np.isfinite(leaf))) for leaf in gradient]
                    assert not any(not_finite), f"{case}: {not_finite} non-finite gradient values"
                    forward_terms = np.asarray(weights * new_tangent)
                    reverse_terms = np.concatenate(
                        [np.ravel(leaf * tangent) for leaf, tangent in zip(gradient, tangents)]
                    )
                    scale = max(np.sum(np.abs(forward_terms)), np.sum(np.abs(reverse_terms)))
                    difference = abs(np.sum(forward_terms) - np.sum(reverse_terms)) / scale
                    print(f"{case}: forward {np.sum(forward_terms):.15e}, reverse {np.sum(reverse_terms):.15e}, "
                          f"difference / sum of magnitudes {difference:.1e}")
                    assert difference < DERIVATIVE_ROUNDING, case
                state = new_state


@pytest.mark.parametrize("boundary, reconstruction", list(itertools.product(_BOUNDARIES, _RECONSTRUCTIONS)))
@pytest.mark.parametrize("backend", list(_BACKENDS))
@pytest.mark.parametrize("num_cells", [ROW, pytest.param(NUM_CELLS, marks=pytest.mark.slow)], ids=["1d", "3d"])
def test_reverse_mode_equals_forward_mode(num_cells, backend, boundary, reconstruction):
    """The gradient through one step from the strong states is finite and equals the forward mode to rounding."""
    problem = _problem(boundary, backend, reconstruction, num_cells=num_cells)
    config, registered_variables, _ = problem
    padded_shape = tuple(cells + 2 * config.num_ghost_cells for cells in num_cells)
    state = jnp.zeros((registered_variables.num_vars, *padded_shape))
    assert _fv_stage_pallas_supported(state, config) == (backend == "pallas")
    _check_reverse_against_forward(problem, ("cold", "jumps", "vacuum", "rarefaction"))


def _corrector_state_and_mask(state, time_step, gamma, config, params, registered_variables):
    """The half-step state the corrector reconstructs and the cells whose faces it corrects (the native stages of
    ``vl2_step``)."""
    boundary_options = (config, params, registered_variables)
    state = _update_ghost_cells(state, *boundary_options)
    base_state = _conserved_from_primitive(state, gamma, config, registered_variables)
    half_step_state, _ = fv_stage(
        state, base_state, 0.5 * time_step, DONOR_CELL, None, None, gamma, *boundary_options
    )
    half_step_state = _update_ghost_cells(half_step_state, *boundary_options)
    reconstruction = config.solver_config.reconstruction
    mask = _flux_update(half_step_state, base_state, time_step, reconstruction, None, gamma, *boundary_options)[2]
    return half_step_state, mask


def _with_face_neighbours(cells):
    """The cells of a mask and those that share a face with them."""
    neighbours = cells
    for axis in range(cells.ndim):
        neighbours = neighbours | np.roll(cells, 1, axis) | np.roll(cells, -1, axis)
    return neighbours


def _at_averaged_van_leer_kink(half_step_state):
    """The cells whose update reads a van Leer slope at the kink of the limiter, where one of its two differences is
    below ``eps^(1/4)`` of the other: the derivative rule of ``_reconstruction._van_leer_half_difference`` takes the
    mean of the two one-sided derivatives there, by design not the derivative of the branch the state is on."""
    state = np.asarray(half_step_state)
    near_kink = np.zeros(state.shape[1:], bool)
    for axis in range(1, state.ndim):
        left = np.abs(state - np.roll(state, 1, axis))
        right = np.abs(np.roll(state, -1, axis) - state)
        is_kink = np.minimum(left, right) <= np.finfo(state.dtype).eps ** 0.25 * np.maximum(left, right)
        slope_at_kink = np.any(is_kink & (np.maximum(left, right) > 0.0), axis=0)
        # The faces of a cell read its own slope and those of its two neighbours along the axis.
        for shift in (-1, 0, 1):
            near_kink |= np.roll(slope_at_kink, shift, axis - 1)
    return near_kink


#: The relative steps of the finite differences, the largest difference of two successive quotients that agree and the
#: largest error of a cell at its best step (relative to the cell's tangent plus a thousandth of the variable's
#: largest one; measured 7e-5), the largest median error (measured 3e-10), and the largest fractions of cells left out:
#: at switching points (measured 3 of 2048) and at PLM's averaged kink (measured 10 %: the densities of the cold state
#: span decades and every cell reads 45 slopes).
DIFFERENCE_STEPS = (1e-4, 1e-5, 1e-6)
QUOTIENTS_AGREE = 1e-4
DIFFERENCE_TOLERANCE = 3e-4
DIFFERENCE_MEDIAN = 1e-8
SWITCHING_FRACTION = 0.01
AVERAGED_KINK_FRACTION = 0.15


@pytest.mark.parametrize(
    "num_cells, backend, boundary, reconstruction",
    [
        (ROW, "native", "diode", "ppm"),
        (ROW, "pallas", "diode", "ppm"),
        (NUM_CELLS, "native", "periodic", "ppm"),
        (NUM_CELLS, "native", "periodic", "plm"),
        pytest.param(NUM_CELLS, "pallas", "periodic", "ppm", marks=pytest.mark.slow),
    ],
    ids=["1d-native-ppm", "1d-pallas-ppm", "3d-native-ppm", "3d-native-plm", "3d-pallas-ppm"],
)
def test_forward_mode_equals_finite_differences(num_cells, backend, boundary, reconstruction):
    """
    On the cold state, where the flux correction replaces part of the faces, the forward-mode tangent of one step
    equals central finite differences in every cell, along a random and an odd-even direction in the state, the time
    step and gamma.

    A cell is left out where the finite differences themselves have no limit: the quotients of no two successive steps
    agree, because the state sits at a switching point of a limiter, of the Riemann solver or of the correction mask.
    With PLM the cells at the averaged kink of the van Leer limiter are left out as well. Neither criterion looks at
    the tangent under test.
    """
    config, registered_variables, params = _problem(boundary, backend, reconstruction, num_cells=num_cells)
    state, time_step = _strong_state("cold", config, registered_variables)
    gamma = jnp.asarray(params.gamma)
    inputs = (state, time_step, gamma)
    assert _fv_stage_pallas_supported(state, config) == (backend == "pallas")

    def step(state, time_step, gamma):
        return vl2_step(state, time_step, gamma, config, params, None, registered_variables)

    half_step_state, mask = _corrector_state_and_mask(*inputs, config, params, registered_variables)
    corrected = np.asarray(mask)
    beside_corrected_faces = _with_face_neighbours(corrected)
    left_out_by_rule = np.zeros(corrected.shape, bool)
    if reconstruction == "plm":
        left_out_by_rule = _at_averaged_van_leer_kink(half_step_state)

    magnitude = np.abs(np.asarray(state))
    odd_even = 1.0 - 2.0 * (np.indices(state.shape[1:]).sum(axis=0) % 2)
    alternating = magnitude * odd_even
    alternating[registered_variables.pressure_index] *= -1.0
    directions = {"random": np.random.default_rng(5).normal(size=state.shape) * magnitude, "odd-even": alternating}

    advance = _compiled(step, *inputs)
    forward_mode = None
    for name, direction in directions.items():
        tangents = (jnp.asarray(direction), 0.1 * time_step, 0.1 * gamma)
        if forward_mode is None:
            forward_mode = _compiled(lambda inputs, tangents: jax.jvp(step, inputs, tangents)[1], inputs, tangents)
        tangent = np.asarray(forward_mode(inputs, tangents))
        quotients = []
        for size in DIFFERENCE_STEPS:
            forth, back = (
                np.asarray(advance(*(value + sign * size * change for value, change in zip(inputs, tangents))))
                for sign in (1.0, -1.0)
            )
            quotients.append((forth - back) / (2.0 * size))

        def difference(first, second):
            """The relative difference per cell, the largest of the variables."""
            largest = np.max(np.abs(second), axis=tuple(range(1, second.ndim)), keepdims=True)
            return np.max(np.abs(first - second) / (np.abs(second) + 1e-3 * largest), axis=0)

        successive = [difference(coarse, fine) for coarse, fine in zip(quotients[:-1], quotients[1:])]
        is_switching = np.min(successive, axis=0) > QUOTIENTS_AGREE
        compared = ~(is_switching | left_out_by_rule)
        errors = np.min([difference(tangent, quotient) for quotient in quotients], axis=0)
        num_bad = np.sum(errors[compared] > DIFFERENCE_TOLERANCE)
        print(
            f"{name}: {corrected.sum()} of {corrected.size} cells corrected; median error {np.median(errors):.1e}, "
            f"largest compared {np.max(errors[compared]):.1e}, beside corrected faces "
            f"{np.max(errors[compared & beside_corrected_faces]):.1e}; {num_bad} bad cells; left out "
            f"{is_switching.sum()} switching, {left_out_by_rule.sum()} at the averaged kink"
        )
        # Both kinds of cells are compared: with corrected faces and with high-order faces only.
        assert np.sum(compared & beside_corrected_faces) > 0.1 * corrected.size
        assert np.sum(compared & ~beside_corrected_faces) > 0
        assert np.mean(is_switching) < SWITCHING_FRACTION
        assert np.mean(left_out_by_rule) < AVERAGED_KINK_FRACTION
        assert num_bad == 0
        assert np.median(errors) < DIFFERENCE_MEDIAN


@pytest.mark.parametrize("boundary", ["diode", "periodic"])
@pytest.mark.parametrize("name", ["cold", "vacuum"])
def test_value_under_differentiation(name, boundary):
    """The native PPM step under differentiation, which takes the discarded fluxes from harmless states, has the
    value of the plain step bit for bit."""
    config, registered_variables, params = _problem(boundary, "native", "ppm")
    state, time_step = _strong_state(name, config, registered_variables)

    def step(state):
        return vl2_step(state, time_step, params.gamma, config, params, None, registered_variables)

    with jax.disable_jit():
        plain_state = step(state)
        differentiated_state, _ = jax.jvp(step, (state,), (0.01 * state,))
    np.testing.assert_array_equal(np.asarray(differentiated_state), np.asarray(plain_state))


@pytest.mark.slow
@pytest.mark.devices(4)
@pytest.mark.parametrize("boundary", ["diode", "periodic"])
@pytest.mark.parametrize("backend", list(_BACKENDS))
def test_reverse_mode_on_a_mesh_equals_forward_mode(backend, boundary, without_shardy):  # noqa: F811
    """On four devices, split along x and y, the gradient through the PPM step is finite and equals the forward
    mode."""
    problem = _problem(boundary, backend, "ppm")
    config, registered_variables, _ = problem
    sharding = _sharding((1, 2, 2, 1))
    padded_shape = tuple(cells + 2 * config.num_ghost_cells for cells in NUM_CELLS)
    with pallas_mesh_context(sharding.mesh, sharding.spec):
        state = jnp.zeros((registered_variables.num_vars, *padded_shape))
        assert _fv_stage_pallas_supported(state, config) == (backend == "pallas")
    _check_reverse_against_forward(problem, ("cold", "jumps"), steps_before=(0,), sharding=sharding)


#: ``_problem`` settings, the states and the steps before the derivative of ``test_reverse_mode_of_other_stages``.
OTHER_STAGES = {
    "hll_1d": ({"boundary": "diode", "riemann_solver": HLL, "num_cells": ROW}, ("cold", "jumps")),
    "glm_mhd": ({"boundary": "open", "mhd": True, "riemann_solver": HLLD}, ("cold", "jumps")),
    "hll": ({"boundary": "periodic", "riemann_solver": HLL}, ("cold", "jumps")),
    "without_flux_correction": ({"boundary": "diode", "flux_correction": False}, ("jumps",)),
}


#: The cases of ``test_reverse_mode_of_other_stages`` that run by default.
FAST_STAGES = (("hll_1d", "native"), ("without_flux_correction", "native"))


@pytest.mark.parametrize(
    "case, backend",
    [
        pytest.param(*case, marks=[] if case in FAST_STAGES else [pytest.mark.slow])
        for case in itertools.product(OTHER_STAGES, _BACKENDS)
        # With HLL and HLLD the PPM stages run natively on either backend (PORT_SPEC D13).
        if case[1] == "native" or case[0] == "without_flux_correction"
    ],
)
def test_reverse_mode_of_other_stages(case, backend):
    """GLM MHD, the HLL solver, and no flux correction (on a state that stays finite without it)."""
    settings, state_names = OTHER_STAGES[case]
    problem = _problem(backend=backend, reconstruction="ppm", **settings)
    _check_reverse_against_forward(problem, state_names, steps_before=(0,))


def _random_face_state(rng, num_faces, mhd):
    """A face state with some negative densities and pressures (``num_faces`` values per variable)."""

    def signs(negative_fraction):
        return np.where(rng.uniform(size=num_faces) < negative_fraction, -1.0, 1.0)

    values = [np.exp(2.0 * rng.normal(size=num_faces)) * signs(0.15)]
    values += [10.0 ** rng.uniform(-1.0, 2.0) * rng.normal(size=num_faces) for _ in range(3)]
    values += [10.0 ** rng.uniform(-4.0, 2.0, size=num_faces) * signs(0.3)]
    if mhd:
        values += [rng.normal(size=num_faces) for _ in range(4)]
    return tuple(jnp.asarray(value) for value in values)


@pytest.mark.parametrize(
    "riemann_solver, mhd",
    [(HLLC, False), (HLLC_EINFELDT, False), (HLL, False), (HLL, True), (HLLD, True)],
    ids=["hllc", "hllc_einfeldt", "hll", "hll_mhd", "hlld"],
)
def test_forward_mode_partials(riemann_solver, mhd):
    """The reverse mode of a face flux is finite wherever the flux is, directly for the HLLC solvers and with
    ``_with_forward_mode_partials`` for HLL and HLLD (whose own reverse mode is not)."""
    rng = np.random.default_rng(1)
    num_faces = 20000
    left, right = (_random_face_state(rng, num_faces, mhd) for _ in range(2))

    def solver_flux(left, right):
        return tuple(_interface_flux_from_states(left, right, ppm_cases.STRONG_GAMMA, 3.0, riemann_solver, mhd))

    def safe_flux(left, right):
        return _with_forward_mode_partials(solver_flux, left, right)

    def reverse_mode_is_finite(flux):
        """The faces whose flux is finite, and those with finite cotangents for every flux component."""
        fluxes, pullback = jax.vjp(flux, left, right)
        is_finite = np.ones(num_faces, bool)
        for component in range(len(fluxes)):
            cotangent = tuple(jnp.full(num_faces, float(index == component)) for index in range(len(fluxes)))
            is_finite &= np.all(np.isfinite(jax.tree.leaves(pullback(cotangent))), axis=0)
        return np.all(np.isfinite(fluxes), axis=0), is_finite

    flux_is_finite, own_reverse_is_finite = reverse_mode_is_finite(solver_flux)
    is_leaking = np.any(flux_is_finite & ~own_reverse_is_finite)
    assert is_leaking == (riemann_solver in SOLVERS_WITH_LEAKING_REVERSE_MODE)
    if not is_leaking:
        return
    _, reverse_is_finite = reverse_mode_is_finite(safe_flux)
    assert np.all(reverse_is_finite[flux_is_finite])
    tangents = tuple(tuple(jnp.asarray(rng.normal(size=num_faces)) * value for value in side) for side in (left, right))
    expected, expected_tangent = jax.jvp(solver_flux, (left, right), tangents)
    fluxes, flux_tangent = jax.jvp(safe_flux, (left, right), tangents)
    np.testing.assert_allclose(np.asarray(fluxes), np.asarray(expected), rtol=ROUNDING)
    expected_tangent, flux_tangent = (
        np.asarray(tangent)[:, flux_is_finite] for tangent in (expected_tangent, flux_tangent)
    )
    np.testing.assert_allclose(
        flux_tangent, expected_tangent, rtol=0.0, atol=1e-12 * np.max(np.abs(expected_tangent))
    )


@pytest.mark.parametrize(
    "boundary",
    [
        "periodic",
        pytest.param(
            "diode",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="float32 with ghost cells: some cotangents overflow on the cold state (PLM and upstream's "
                "code as well), a known limit of the derivative in single precision",
            ),
        ),
    ],
)
def test_reverse_mode_in_single_precision(boundary):
    """In float32, the precision of the production runs, the gradient through a PPM step from the cold state is finite
    and equals the forward mode to rounding in a periodic box, not with ghost cells."""
    with jax.enable_x64(False):
        config, registered_variables, params = _problem(boundary, "native", "ppm")
        state, time_step = _strong_state("cold", config, registered_variables)
        assert state.dtype == jnp.float32

        def step(state):
            return vl2_step(state, time_step, params.gamma, config, params, None, registered_variables)

        rng = np.random.default_rng(1)
        weights = jnp.asarray(rng.normal(size=state.shape), jnp.float32)
        state_tangent = jnp.asarray(rng.normal(size=state.shape), jnp.float32) * jnp.abs(state)

        def both_modes(state, state_tangent, weights):
            return jax.jvp(step, (state,), (state_tangent,))[1], jax.vjp(step, state)[1](weights)[0]

        arguments = (state, state_tangent, weights)
        results = _compiled(both_modes, *arguments)(*arguments)
        new_tangent, gradient = (np.asarray(value, np.float64) for value in results)
        assert np.all(np.isfinite(new_tangent))
        assert np.all(np.isfinite(gradient)), f"{np.sum(~np.isfinite(gradient))} non-finite gradient values"
        forward_terms, reverse_terms = np.asarray(weights) * new_tangent, gradient * np.asarray(state_tangent)
        scale = max(np.sum(np.abs(forward_terms)), np.sum(np.abs(reverse_terms)))
        assert abs(np.sum(forward_terms) - np.sum(reverse_terms)) < 1e-4 * scale
