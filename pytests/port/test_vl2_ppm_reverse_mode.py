"""
The reverse mode through a VL2 step with the PPM corrector on strong states (fork feature F12, ``port/PORT_SPEC.md``
task FV3).

The parabolic face values of a strong state overshoot to negative pressures, whose fluxes are not a number. The stage
discards them (the first-order flux correction replaces them; the faces between two ghost cells never reach the
interior), so the state and the forward-mode tangent are finite, but the reverse mode multiplies their zero cotangent
with undefined partial derivatives. ``_finite_volume/_discarded_faces.py`` evaluates the discarded fluxes on harmless
states in the derivative.

* ``test_reverse_mode_equals_forward_mode``: one step from strong states (cold noise at Mach 1e4, jumps, near vacuum,
  strong rarefactions; from the initial state and from the state a few steps later) with PPM and PLM, the native
  stages and the fused Pallas stages (interpret mode), open, diode and periodic boundaries: the gradient of a random
  linear loss is finite and gives the directional derivative of the forward mode to rounding, with respect to the
  state, the time step and gamma.
* ``test_value_under_differentiation``: the step under differentiation has the value of the plain step bit for bit,
  evaluated operation by operation (compiled programs differ at round-off by XLA's fusion).
* ``test_reverse_mode_on_a_mesh_equals_forward_mode``: the same on four devices, split (1, 2, 2, 1).
* ``test_reverse_mode_of_other_stages``: GLM MHD (HLLD) and the HLL solver, which keep faces with a negative pressure
  whose flux is finite, and hydrodynamics without the flux correction (only the faces between ghost cells are
  discarded).
* ``test_forward_mode_partials``: the flux with the partial derivatives of the forward mode on random face states,
  unphysical ones included: the value and the tangent are those of the solver, and its reverse mode is finite
  wherever the flux is; and HLLC never returns a finite flux whose reverse mode is not.

    JAX_PLATFORMS=cpu python -m pytest -m "" pytests/port/test_vl2_ppm_reverse_mode.py

The compilation of a derivative takes about a minute; most combinations are marked slow (deselected by default).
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
    SOLVERS_FINITE_ON_UNPHYSICAL_STATES,
    _with_forward_mode_partials,
)
from astronomix._finite_volume._integrators import vl2_step
from astronomix._finite_volume._interface_frame import _interface_flux_from_states
from astronomix._finite_volume._stage_pallas import _fv_stage_pallas_supported
from astronomix._pallas_helpers import pallas_mesh_context
from astronomix.time_stepping._utils import _pad

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _ppm_cases as ppm_cases  # noqa: E402
from test_vl2_sharded_ghost_cells import _sharding, without_shardy  # noqa: E402, F401 (a fixture)

pytestmark = pytest.mark.x64

_BOUNDARIES = {"open": OPEN_BOUNDARY, "diode": OPEN_BOUNDARY_DIODE, "periodic": PERIODIC_BOUNDARY}
_BACKENDS = {
    "native": BackendConfig(backend=NATIVE_JAX),
    "pallas": BackendConfig(backend=PALLAS, pallas_interpret=True, pallas_block_shape=(4, 4, 8)),
}
_RECONSTRUCTIONS = {"ppm": PIECEWISE_PARABOLIC, "plm": PIECEWISE_LINEAR}

#: The cells per axis (periodic shards of 8 x 8 cells, ghost-cell shards of 11 x 11, which the wrapper extends).
NUM_CELLS = (16, 16, 8)

#: The steps after which the derivative of the next step is taken.
STEPS_BEFORE = (0, 3)

#: Rounding tolerance of the fluxes of a face.
ROUNDING = 1e-12

#: Largest difference between reverse and forward mode, relative to the sum of the magnitudes of the terms of the
#: contraction (the terms of the near-vacuum states cancel to a small sum). At Mach 1e4 rounding reaches 5e-12, with
#: PLM as well; the other states agree to 1e-15.
DERIVATIVE_ROUNDING = 1e-10

#: XLA:CPU spends minutes on the optimisation of these derivatives; the numerics differ at round-off only.
_FAST_COMPILE = {"xla_backend_optimization_level": 0, "xla_llvm_disable_expensive_passes": True}


def _problem(boundary, backend, reconstruction, flux_correction=True, mhd=False, riemann_solver=HLLC):
    """The finalized configuration, the registry and the parameters of a box with the strong states."""
    boundary_1d = BoundarySettings1D(_BOUNDARIES[boundary], _BOUNDARIES[boundary])
    config = SimulationConfig(
        dimensionality=3,
        box_size=StaticFloatVector(*(cells / 16.0 for cells in NUM_CELLS)),
        num_cells=StaticIntVector(*NUM_CELLS),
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
        backend_config=_BACKENDS[backend],
        boundary_settings=BoundarySettings(boundary_1d, boundary_1d, boundary_1d),
        progress_bar=False,
    )
    registered_variables = get_registered_variables(config)
    config = finalize_config(config, (registered_variables.num_vars, *NUM_CELLS))
    params = SimulationParams(
        gamma=ppm_cases.STRONG_GAMMA,
        minimum_density=ppm_cases.STRONG_DENSITY_FLOOR,
        minimum_pressure=ppm_cases.STRONG_PRESSURE_FLOOR,
    )
    return config, registered_variables, params


def _padded_state(fields, config, registered_variables):
    """The primitive state (with ghost cells) of ``(density, velocity, pressure)``, in MHD with a sheared field."""
    density, velocity, pressure = fields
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
        velocity_x=jnp.asarray(velocity[0]),
        velocity_y=jnp.asarray(velocity[1]),
        velocity_z=jnp.asarray(velocity[2]),
        gas_pressure=jnp.asarray(pressure),
        **magnetic_fields,
    )
    return _pad(state, config) if config.num_ghost_cells else state


def _check_reverse_against_forward(problem, state_names, steps_before=STEPS_BEFORE, sharding=None):
    """Compare the reverse with the forward mode of one step from the strong states, after ``steps_before`` steps."""
    config, registered_variables, params = problem

    def step(state, time_step, gamma):
        return vl2_step(state, time_step, gamma, config, params, None, registered_variables)

    def compiled(function, *arguments):
        return jax.jit(function).lower(*arguments).compile(compiler_options=_FAST_COMPILE)

    def forward(inputs, tangents):
        return jax.jvp(step, inputs, tangents)

    def reverse(inputs, weights):
        new_state, pullback = jax.vjp(step, *inputs)
        return new_state, pullback(weights)

    rng = np.random.default_rng(17)
    states, time_steps = ppm_cases.strong_states(NUM_CELLS)
    mesh, spec = (None, None) if sharding is None else (sharding.mesh, sharding.spec)
    programs = None
    with pallas_mesh_context(mesh, spec):
        for name in state_names:
            time_step = jnp.asarray(time_steps[name])
            gamma = jnp.asarray(params.gamma)
            state = _padded_state(states[name], config, registered_variables)
            weights = jnp.asarray(rng.normal(size=state.shape))
            state_tangent = jnp.asarray(rng.normal(size=state.shape)) * jnp.abs(state)
            if sharding is not None:
                state, weights, state_tangent = jax.device_put((state, weights, state_tangent), sharding)
            tangents = (state_tangent, 0.1 * time_step, 0.1 * gamma)
            if programs is None:
                inputs = (state, time_step, gamma)
                programs = (
                    compiled(step, *inputs),
                    compiled(forward, inputs, tangents),
                    compiled(reverse, inputs, weights),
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


#: The combinations of ``test_reverse_mode_equals_forward_mode`` that run by default.
FAST_COMBINATIONS = (("native", "diode", "ppm"), ("native", "periodic", "ppm"), ("pallas", "diode", "ppm"))


@pytest.mark.parametrize(
    "backend, boundary, reconstruction",
    [
        pytest.param(*combination, marks=[] if combination in FAST_COMBINATIONS else [pytest.mark.slow])
        for combination in itertools.product(_BACKENDS, _BOUNDARIES, _RECONSTRUCTIONS)
    ],
)
def test_reverse_mode_equals_forward_mode(backend, boundary, reconstruction):
    """The gradient through one step from the strong states is finite and equals the forward mode to rounding."""
    problem = _problem(boundary, backend, reconstruction)
    config, registered_variables, _ = problem
    padded_shape = tuple(cells + 2 * config.num_ghost_cells for cells in NUM_CELLS)
    state = jnp.zeros((registered_variables.num_vars, *padded_shape))
    assert _fv_stage_pallas_supported(state, config) == (backend == "pallas")
    _check_reverse_against_forward(problem, ("cold", "jumps", "vacuum", "rarefaction"))


@pytest.mark.parametrize("boundary", ["diode", "periodic"])
@pytest.mark.parametrize("name", ["cold", "vacuum"])
def test_value_under_differentiation(name, boundary):
    """The native PPM step under differentiation, which takes the discarded fluxes from harmless states, has the
    value of the plain step bit for bit."""
    config, registered_variables, params = _problem(boundary, "native", "ppm")
    states, time_steps = ppm_cases.strong_states(NUM_CELLS)
    state = _padded_state(states[name], config, registered_variables)

    def step(state):
        return vl2_step(state, time_steps[name], params.gamma, config, params, None, registered_variables)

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
    "glm_mhd": ({"boundary": "open", "mhd": True, "riemann_solver": HLLD}, ("cold", "jumps")),
    "hll": ({"boundary": "periodic", "riemann_solver": HLL}, ("cold", "jumps")),
    "without_flux_correction": ({"boundary": "diode", "flux_correction": False}, ("jumps",)),
}


@pytest.mark.parametrize("backend", ["native", pytest.param("pallas", marks=pytest.mark.slow)])
@pytest.mark.parametrize("case", list(OTHER_STAGES))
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
    assert is_leaking == (riemann_solver in SOLVERS_FINITE_ON_UNPHYSICAL_STATES)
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
