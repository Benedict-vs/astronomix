"""
The PPM corrector of the VL2 scheme (fork feature F12, ``port/PORT_SPEC.md`` task FV3):
``FVSolverConfig(time_integrator=VL2, reconstruction=PIECEWISE_PARABOLIC)``, AthenaPK's ``ppm_simple.hpp``
(``_finite_volume/_reconstruction_ppm.py``) in the corrector, donor cell in the predictor.

* ``test_face_values_equal_fork``: the PPM face states of fixed states (smooth, jumps with plateaus, local extrema,
  round-off level curvatures and near vacuum, noise) along all three axes equal the fork's (golden from its main,
  ``make_golden_vl2_ppm.py``): bit for bit on the CPU, to rounding elsewhere; and they are not the PLM face states.
* ``test_run_equals_fork``: one VL2 step and a few CFL steps in the settings of the CGOLS finite-volume runs (HLLC,
  first-order flux correction, hard floor, ``SIMPLE_SOURCE`` external gravity, open and diode boundaries) equal the
  fork's final states to rounding.
* ``test_pallas_equals_native``: the fused Pallas stage (interpret mode) runs the PPM corrector (asserted, not a
  fallback) and equals the native stages to rounding, with ghost cells and on the periodic-roll layout.
* ``test_pallas_takes_the_ppm_kernel_with_hllc_only`` / ``test_ppm_without_hllc_equals_native``: with the other
  Riemann solvers the stages run natively on the Pallas backend, with a warning, as the compiled kernel would differ
  from the native stage at unphysical face states (``port/PORT_SPEC.md`` D13).
* ``test_ppm_converges_at_second_order`` / ``test_ppm_shock_tube_not_worse_than_plm``: a smooth density wave advected
  once through a periodic box converges at second order (the order of the VL2 time integration) with a smaller error
  than PLM; on the Sod shock tube the L1 error of the density is not larger than PLM's.
* ``test_reverse_mode_with_adjoint_kernels_equals_native``: the adjoint kernels hold PLM only, so with PPM the
  reverse mode takes the tangent of the native stage: its gradient equals the native backend's.
* ``test_known_limitation_negative_ppm_face_state_keeps_its_flux``: pins a limitation inherited from the fork
  (``port/PORT_SPEC.md`` D13); a fix has to change this test.
* The configuration: three ghost cells (a larger number is kept), the periodic-roll layout for a periodic box, the
  rejected combinations (other integrators, constrained transport, the LLF solver, a barotropic gas), MHD with GLM
  allowed as in the fork, and a step with too few ghost cells refused.

    JAX_PLATFORMS=cpu python -m pytest pytests/port/test_vl2_ppm.py

The four-device tests are in ``test_vl2_ppm_sharded.py``, the compiled GPU kernel in ``test_vl2_shard_layout_gpu.py``.
"""

# general
import os
import sys
import warnings

# testing
import pytest

# jax
import jax
import jax.numpy as jnp

# numerics
import numpy as np

# astronomix constants
from astronomix import (
    BACKWARDS,
    CONSTRAINED_TRANSPORT,
    DONOR_CELL,
    FINITE_VOLUME,
    HLL,
    HLLC,
    HLLC_EINFELDT,
    HLLD,
    ISOTHERMAL,
    LAX_FRIEDRICHS,
    MUSCL_HANCOCK,
    NATIVE_JAX,
    OPEN_BOUNDARY,
    OPEN_BOUNDARY_DIODE,
    PALLAS,
    PERIODIC_BOUNDARY,
    PIECEWISE_LINEAR,
    PIECEWISE_PARABOLIC,
    POLYTROPIC,
    RK2_SSP,
    VAN_LEER,
    VL2,
)
from astronomix.option_classes.simulation_config import (
    GHOST_CELLS,
    PERIODIC_ROLL,
    POSITIVITY_HARD_FLOOR,
    SIMPLE_SOURCE,
    StaticFloatVector,
    StaticIntVector,
)

# astronomix containers
from astronomix import (
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    FVSolverConfig,
    GravityConfig,
    PositivityConfig,
    SimulationConfig,
    SimulationParams,
)

# astronomix functions
from astronomix import (
    construct_primitive_state,
    finalize_config,
    get_registered_variables,
    time_integration,
)
import astronomix._finite_volume._integrators as fv_integrators
import astronomix._finite_volume._stage_pallas as stage_pallas
from astronomix._finite_volume._integrators import vl2_step
from astronomix._finite_volume._reconstruction import _reconstructed_face_states
from astronomix._finite_volume._stage import _conserved_from_primitive, _flux_update
from astronomix.data_classes.simulation_helper_data import get_helper_data
from astronomix.test_setups.hydrodynamics.shock_tube1D import setup_sod_shock_tube, sod_shock_tube_solution
from astronomix.time_stepping._utils import _pad

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _ppm_cases as ppm_cases  # noqa: E402
import _vl2_gravity_cases as cases  # noqa: E402
from _triton_max_min import triton_max_min  # noqa: E402

GOLDEN_PATH = os.path.join(_HERE, "golden", "vl2_ppm.npz")

pytestmark = pytest.mark.x64

#: The fork's commit the golden results come from (``make_golden_vl2_ppm.py`` records it).
FORK_COMMIT = "3f5b3df41c698bc2cbd8df3ba0852121c25bc47d"

#: Rounding tolerance of the comparisons (relative to the largest value of each variable). The full steps are compared
#: with it and not bit for bit: XLA:CPU's code for a step can depend on the thread count at the 1e-16 level.
ROUNDING = 1e-12

_OPEN = BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY)
_DIODE = BoundarySettings1D(OPEN_BOUNDARY_DIODE, OPEN_BOUNDARY_DIODE)
_PERIODIC = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)
_BOUNDARIES = {"open": _OPEN, "diode": _DIODE, "periodic": _PERIODIC}

_NATIVE = BackendConfig(backend=NATIVE_JAX)
_PALLAS_INTERPRET = BackendConfig(backend=PALLAS, pallas_interpret=True)

#: The scheme of the CGOLS finite-volume runs with ``CGOLS_FV_RECON=ppm``.
_PPM_SOLVER = FVSolverConfig(
    time_integrator=VL2,
    riemann_solver=HLLC,
    reconstruction=PIECEWISE_PARABOLIC,
    limiter=VAN_LEER,
    first_order_flux_correction=True,
)
_SIMPLE_EXTERNAL = GravityConfig(self_gravity=False, self_gravity_version=SIMPLE_SOURCE, external_potential=True)


def _relative_difference(state, reference):
    """The largest difference per variable relative to the variable's largest magnitude, over the variables."""
    scale = np.max(np.abs(reference), axis=tuple(range(1, reference.ndim)), keepdims=True)
    return float(np.max(np.abs(state - reference) / scale))


# -------------------------------------------------------------
# ===================== ↓ Face values ↓ =======================
# -------------------------------------------------------------


def _port_face_states(state, axis, reconstruction=PIECEWISE_PARABOLIC):
    """The port's face states of ``state`` along ``axis`` (1-based)."""
    reconstruct = jax.jit(_reconstructed_face_states, static_argnums=(1, 2, 3))
    left, right = reconstruct(jnp.asarray(state), axis, reconstruction, VAN_LEER)
    return np.asarray(left), np.asarray(right)


def test_golden_is_from_the_fork():
    """The golden file holds the commit of the fork's main it was computed with."""
    with np.load(GOLDEN_PATH) as golden:
        assert str(golden["fork_commit"]) == FORK_COMMIT


@pytest.mark.parametrize("axis", [1, 2, 3])
@pytest.mark.parametrize("name", sorted(ppm_cases.face_value_states()))
def test_face_values_equal_fork(name, axis):
    """The PPM face states equal the fork's: bit for bit on the CPU, to rounding elsewhere."""
    state = ppm_cases.face_value_states()[name]
    left, right = _port_face_states(state, axis)
    with np.load(GOLDEN_PATH) as golden:
        expected_left = golden[f"faces_{name}_axis{axis}_left"]
        expected_right = golden[f"faces_{name}_axis{axis}_right"]
    if jax.default_backend() == "cpu":
        np.testing.assert_array_equal(left, expected_left)
        np.testing.assert_array_equal(right, expected_right)
    else:
        assert _relative_difference(left, expected_left) < ROUNDING
        assert _relative_difference(right, expected_right) < ROUNDING


@pytest.mark.parametrize("axis", [1, 2, 3])
@pytest.mark.parametrize("name", ["smooth", "noise"])
def test_face_values_are_not_plm(name, axis):
    """On smooth and noisy states the PPM face states differ from the PLM ones (the reconstruction is PPM, not PLM
    under another name; on piecewise-constant or linear data the two agree)."""
    state = ppm_cases.face_value_states()[name]
    for ppm_faces, plm_faces in zip(_port_face_states(state, axis), _port_face_states(state, axis, PIECEWISE_LINEAR)):
        assert _relative_difference(ppm_faces, plm_faces) > 1e-3


def test_face_values_of_a_parabola_are_exact():
    """Away from extrema, PPM reproduces the cell averages of a parabola exactly at the faces (its interface values
    are fourth order): a monotone quadratic along x."""
    num_cells = 16
    faces = np.arange(num_cells + 1, dtype=np.float64)
    # Cell averages of q(x) = 1 + x + 0.01 x^2 over [i, i + 1], monotone on the grid.
    antiderivative = faces + 0.5 * faces**2 + 0.01 * faces**3 / 3.0
    averages = np.diff(antiderivative)
    state = np.broadcast_to(averages[None, :, None, None], (1, num_cells, 2, 2))
    left, right = _port_face_states(state, 1)
    exact = 1.0 + faces + 0.01 * faces**2
    # The face i - 1/2 is stored at index i; the stencil wraps around the ends, so only the cells three away count.
    interior = slice(3, num_cells - 2)
    np.testing.assert_allclose(left[0, interior, 0, 0], exact[interior], rtol=1e-13)
    np.testing.assert_allclose(right[0, interior, 0, 0], exact[interior], rtol=1e-13)


# -------------------------------------------------------------
# ===================== ↑ Face values ↑ =======================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ==================== ↓ Runs vs the fork ↓ ===================
# -------------------------------------------------------------


def _gravity_case_run(name, backend_config=_NATIVE):
    """A run of ``_ppm_cases.RUNS`` with the port; returns the final primitive state and the finalized config."""
    fixed_timestep, end_time, boundary = ppm_cases.run_settings(name, cases)
    fields = cases.initial_fields()
    config = SimulationConfig(
        dimensionality=3,
        box_size=StaticFloatVector(*cases.BOX_SIZE),
        num_cells=StaticIntVector(*cases.NUM_CELLS),
        solver_mode=FINITE_VOLUME,
        solver_config=_PPM_SOLVER,
        positivity_config=PositivityConfig(per_step_mode=POSITIVITY_HARD_FLOOR),
        backend_config=backend_config,
        boundary_settings=BoundarySettings(*(_BOUNDARIES[boundary],) * 3),
        gravity_config=_SIMPLE_EXTERNAL,
        fixed_timestep=fixed_timestep,
        num_timesteps=1,
        progress_bar=False,
    )
    params = SimulationParams(
        t_end=end_time,
        gamma=cases.GAMMA,
        C_cfl=cases.C_CFL,
        minimum_density=cases.MINIMUM_DENSITY,
        minimum_pressure=cases.MINIMUM_PRESSURE,
        gravitational_potential=jnp.asarray(fields["potential"]),
    )
    registered_variables = get_registered_variables(config)
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=jnp.asarray(fields["density"]),
        velocity_x=jnp.asarray(fields["velocity_x"]),
        velocity_y=jnp.asarray(fields["velocity_y"]),
        velocity_z=jnp.asarray(fields["velocity_z"]),
        gas_pressure=jnp.asarray(fields["gas_pressure"]),
    )
    config = finalize_config(config, state.shape)
    return np.asarray(time_integration(state, config, params, registered_variables)), config


@pytest.mark.parametrize("name", list(ppm_cases.RUNS))
def test_run_equals_fork(name):
    """One VL2 step / a few CFL steps with PPM in the CGOLS finite-volume settings equal the fork's to rounding."""
    with np.load(GOLDEN_PATH) as golden:
        reference = golden[f"run_{name}"]
    final, config = _gravity_case_run(name)
    assert config.solver_config.reconstruction == PIECEWISE_PARABOLIC
    assert config.num_ghost_cells == 3 and config.boundary_handling == GHOST_CELLS
    assert config.gravity_config.self_gravity_version == SIMPLE_SOURCE
    assert final.shape == reference.shape
    difference = _relative_difference(final, reference)
    bitwise = np.array_equal(final, reference)
    print(f"{name}: largest relative difference port vs fork {difference:.3e} (bitwise: {bitwise})")
    assert difference < ROUNDING


# -------------------------------------------------------------
# ==================== ↑ Runs vs the fork ↑ ===================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ================= ↓ Pallas equals native ↓ ==================
# -------------------------------------------------------------


@pytest.fixture
def kernel_reconstructions(monkeypatch):
    """The reconstructions of the fused stage kernel's builds and the stages the integrators ran on it, in a fresh
    trace (the jit caches are cleared before and after)."""
    reconstructions = []
    stages = []
    build = stage_pallas._fv_stage_pallas_local
    fused_stage = fv_integrators._fv_stage_pallas

    def recording_build(*args, **kwargs):
        reconstructions.append(kwargs["reconstruction"])
        return build(*args, **kwargs)

    def counting_stage(*args, **kwargs):
        stages.append(kwargs["reconstruction"])
        return fused_stage(*args, **kwargs)

    monkeypatch.setattr(stage_pallas, "_fv_stage_pallas_local", recording_build)
    monkeypatch.setattr(fv_integrators, "_fv_stage_pallas", counting_stage)
    jax.clear_caches()
    yield reconstructions, stages
    jax.clear_caches()


@pytest.mark.parametrize("name", ["fixed_step", "adaptive_diode"])
def test_pallas_equals_native(name, kernel_reconstructions):
    """The fused stage kernel (interpret mode) runs the PPM corrector with ghost cells and equals the native stages."""
    reconstructions, stages = kernel_reconstructions
    pallas_final, _ = _gravity_case_run(name, _PALLAS_INTERPRET)
    assert PIECEWISE_PARABOLIC in stages, "the corrector did not take the fused kernel"
    assert PIECEWISE_PARABOLIC in reconstructions
    native_final, _ = _gravity_case_run(name)
    difference = _relative_difference(pallas_final, native_final)
    print(f"{name}: largest relative difference Pallas vs native {difference:.3e}")
    assert difference < ROUNDING


def _periodic_box(backend_config, reconstruction=PIECEWISE_PARABOLIC, num_cells=(8, 16, 8)):
    """A periodic box (periodic-roll layout) with a blast and shear, two fixed steps; returns the final state and the
    finalized config."""
    config = SimulationConfig(
        dimensionality=3,
        box_size=StaticFloatVector(*(n / 16.0 for n in num_cells)),
        num_cells=StaticIntVector(*num_cells),
        solver_mode=FINITE_VOLUME,
        solver_config=_PPM_SOLVER._replace(reconstruction=reconstruction),
        positivity_config=PositivityConfig(per_step_mode=POSITIVITY_HARD_FLOOR),
        backend_config=backend_config,
        boundary_settings=BoundarySettings(_PERIODIC, _PERIODIC, _PERIODIC),
        fixed_timestep=True,
        num_timesteps=2,
        progress_bar=False,
    )
    rng = np.random.default_rng(5)
    x, y, z = np.meshgrid(*[np.arange(n) - 0.5 * n + 0.5 for n in num_cells], indexing="ij")
    registered_variables = get_registered_variables(config)
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=jnp.asarray(1.0 + 0.5 * np.tanh(y) + 0.1 * rng.uniform(size=num_cells)),
        velocity_x=jnp.asarray(0.5 * np.sin(2.0 * np.pi * y / num_cells[1])),
        velocity_y=jnp.asarray(0.2 * rng.normal(size=num_cells)),
        velocity_z=jnp.asarray(0.3 * np.cos(2.0 * np.pi * x / num_cells[0])),
        gas_pressure=jnp.asarray(1.0 + 20.0 * np.exp(-(x**2 + y**2 + z**2) / 3.0)),
    )
    config = finalize_config(config, state.shape)
    params = SimulationParams(t_end=4e-3, gamma=5.0 / 3.0, minimum_density=1e-6, minimum_pressure=1e-8)
    return np.asarray(time_integration(state, config, params, registered_variables)), config


def test_pallas_equals_native_periodic_roll(kernel_reconstructions):
    """On the periodic-roll layout the fused kernel runs the PPM corrector and equals the native stages."""
    reconstructions, stages = kernel_reconstructions
    pallas_final, config = _periodic_box(_PALLAS_INTERPRET)
    assert config.boundary_handling == PERIODIC_ROLL and config.num_ghost_cells == 0
    assert PIECEWISE_PARABOLIC in stages and PIECEWISE_PARABOLIC in reconstructions
    native_final, _ = _periodic_box(_NATIVE)
    difference = _relative_difference(pallas_final, native_final)
    print(f"periodic roll: largest relative difference Pallas vs native {difference:.3e}")
    assert difference < ROUNDING
    plm_final, _ = _periodic_box(_NATIVE, PIECEWISE_LINEAR)
    assert _relative_difference(native_final, plm_final) > 1e-4


def _supported(config, num_cells=(8, 8, 8)):
    """Whether the stages of ``config`` take the fused kernel, and the warnings of the predicate."""
    registered_variables = get_registered_variables(config)
    padded_shape = tuple(cells + 2 * config.num_ghost_cells for cells in num_cells)
    state = jnp.ones((registered_variables.num_vars, *padded_shape))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        supported = stage_pallas._fv_stage_pallas_supported(state, config)
        adjoint = stage_pallas._fv_stage_adjoint_kernels_selected(state, config, registered_variables)
    return supported, adjoint, [str(warning.message) for warning in caught]


@pytest.mark.parametrize(
    "riemann_solver, mhd",
    [(HLLC, False), (HLL, False), (HLLC_EINFELDT, False), (HLL, True), (HLLD, True)],
    ids=["hllc", "hll", "hllc_einfeldt", "hll_mhd", "hlld"],
)
def test_pallas_takes_the_ppm_kernel_with_hllc_only(riemann_solver, mhd):
    """PPM takes the fused kernel with HLLC; with any other solver the predicate (and with it the adjoint kernels)
    refuses it with a warning that names the reason. PLM and donor cell keep the kernel with every solver."""
    pallas = BackendConfig(backend=PALLAS, pallas_interpret=True, pallas_adjoint=True)
    solver_config = _PPM_SOLVER._replace(riemann_solver=riemann_solver)
    options = dict(mhd=mhd, differentiation_mode=BACKWARDS, backend_config=pallas)
    for boundary in (_DIODE, _PERIODIC):
        supported, adjoint, messages = _supported(_finalized(solver_config, boundary, **options))
        assert supported == (riemann_solver == HLLC) and not adjoint
        assert bool(messages) == (not supported)
        assert all("HLLC Riemann solver only" in message and "native backend" in message for message in messages)
        for reconstruction in (PIECEWISE_LINEAR, DONOR_CELL):
            config = _finalized(solver_config._replace(reconstruction=reconstruction), boundary, **options)
            supported, _, messages = _supported(config)
            assert supported and not messages
    # The native backend asks for no kernel: no warning.
    options["backend_config"] = _NATIVE
    assert _supported(_finalized(solver_config, _DIODE, **options)) == (False, False, [])


def _row_with_unphysical_faces(riemann_solver, backend_config):
    """The smallest example with a negative parabolic face state (``port/PORT_SPEC.md`` D13), a periodic row of eight
    cells at rest: the finalized configuration, registry, state, time step and face index of that state."""
    row = jnp.asarray([0.01, 0.1, 0.01, 0.01, 0.1, 1.0, 0.01, 0.1])
    config = SimulationConfig(
        dimensionality=1,
        box_size=0.5,
        num_cells=8,
        solver_mode=FINITE_VOLUME,
        solver_config=_PPM_SOLVER._replace(riemann_solver=riemann_solver),
        boundary_settings=_PERIODIC,
        backend_config=backend_config,
    )
    registered_variables = get_registered_variables(config)
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=row,
        velocity_x=jnp.zeros(8),
        gas_pressure=row,
    )
    return finalize_config(config, state.shape), registered_variables, state, 6.455e-3, 3


@pytest.mark.parametrize("triton_rule", [False, True], ids=["interpret", "triton_max_min"])
@pytest.mark.parametrize("riemann_solver", [HLL, HLLC_EINFELDT], ids=["hll", "hllc_einfeldt"])
def test_ppm_without_hllc_equals_native(riemann_solver, triton_rule, monkeypatch, kernel_reconstructions):
    """A PPM step with HLL or HLLC_EINFELDT on the Pallas backend is the native step bit for bit, also with the ``max``
    and ``min`` of the compiled kernel. The control: with that rule the kernel itself, taken in spite of the
    predicate, differs from the native step by more than a percent."""
    _, stages = kernel_reconstructions
    row_backend = _PALLAS_INTERPRET._replace(pallas_block_shape=(4,))

    def step(backend_config):
        config, registered_variables, state, time_step, _ = _row_with_unphysical_faces(riemann_solver, backend_config)
        return np.asarray(vl2_step(state, time_step, 5.0 / 3.0, config, SimulationParams(), None, registered_variables))

    native_state = step(_NATIVE)
    with triton_max_min(triton_rule):
        with pytest.warns(UserWarning, match="HLLC Riemann solver only"):
            state = step(row_backend)
        assert not stages, "the step took the fused kernel"
        np.testing.assert_array_equal(state, native_state)
        if triton_rule:
            monkeypatch.setattr(fv_integrators, "_fv_stage_pallas_supported", lambda state, config: True)
            jax.clear_caches()
            kernel_state = step(row_backend)
            assert PIECEWISE_PARABOLIC in stages
            assert _relative_difference(kernel_state, native_state) > 0.01


# -------------------------------------------------------------
# ================= ↑ Pallas equals native ↑ ==================
# -------------------------------------------------------------

def test_reverse_mode_with_adjoint_kernels_equals_native():
    """With ``pallas_adjoint`` the adjoint kernels are not selected for PPM (they are for PLM on the same state), and
    the gradient of a loss through one VL2 step equals the native backend's."""
    gradients = {}
    for name, backend_config in (
        ("pallas", BackendConfig(backend=PALLAS, pallas_interpret=True, pallas_adjoint=True)),
        ("native", _NATIVE),
    ):
        config = _finalized(_PPM_SOLVER, _DIODE, differentiation_mode=BACKWARDS, backend_config=backend_config)
        registered_variables = get_registered_variables(config)
        rng = np.random.default_rng(9)
        state = _pad(jnp.ones((registered_variables.num_vars, 8, 8, 8)), config)
        state = state + 0.2 * jnp.asarray(rng.uniform(size=state.shape))
        weights = jnp.asarray(rng.normal(size=state.shape))
        params = SimulationParams()
        if name == "pallas":
            assert stage_pallas._fv_stage_pallas_supported(state, config)
            assert not stage_pallas._fv_stage_adjoint_kernels_selected(state, config, registered_variables)
            plm_config = config._replace(solver_config=config.solver_config._replace(reconstruction=PIECEWISE_LINEAR))
            assert stage_pallas._fv_stage_adjoint_kernels_selected(state, plm_config, registered_variables)

        def loss(state):
            new_state = vl2_step(state, 2e-3, 5.0 / 3.0, config, params, get_helper_data(config), registered_variables)
            return jnp.sum(weights * new_state)

        gradients[name] = np.asarray(jax.grad(loss)(state))
    assert np.all(np.isfinite(gradients["native"]))
    difference = _relative_difference(gradients["pallas"], gradients["native"])
    print(f"gradient Pallas (adjoint kernels requested) vs native {difference:.3e}")
    assert difference < ROUNDING


# -------------------------------------------------------------
# ================= ↓ Known limitation (D13) ↓ ================
# -------------------------------------------------------------


@pytest.mark.parametrize("riemann_solver", [HLLC, HLLC_EINFELDT], ids=["hllc", "hllc_einfeldt"])
def test_known_limitation_negative_ppm_face_state_keeps_its_flux(riemann_solver):
    """
    A limitation inherited from the fork's main, not a wanted property (``port/PORT_SPEC.md`` D13): the first-order
    flux correction tests the updated cells only, so a face whose parabolic state has a negative density and pressure
    keeps its flux where HLLC returns a finite one and both cells stay positive. The smallest example, gas at rest in a
    periodic row: the face between cells 2 and 3 has the right state rho = p = -0.005 and a positive mass flux, no
    cell is flagged, and the density of cell 3 differs from the donor-cell update. A fix that flags such faces has to
    change the ``HLLC`` case. ``HLLC_EINFELDT`` returns no number for the face, so both its cells are flagged (natively;
    the kernel compiled for a GPU returns a finite flux, see D13).
    """
    # The face i - 1/2 of cell i = 3.
    config, registered_variables, state, time_step, face = _row_with_unphysical_faces(riemann_solver, _NATIVE)
    gamma = 5.0 / 3.0
    left_states, right_states = _port_face_states(state, 1)
    for index in (registered_variables.density_index, registered_variables.pressure_index):
        np.testing.assert_allclose(left_states[index, face], 0.01, rtol=1e-12)
        np.testing.assert_allclose(right_states[index, face], -0.005, rtol=1e-12)

    def update(reconstruction):
        """The conserved state, the fluxes and the flagged cells of one stage from the state."""
        base_state = _conserved_from_primitive(state, gamma, config, registered_variables)
        new_state, fluxes, mask = _flux_update(
            state, base_state, time_step, reconstruction, None, gamma, config, SimulationParams(), registered_variables
        )
        return np.asarray(new_state), np.asarray(fluxes[0]), np.asarray(mask)

    density_index = registered_variables.density_index
    new_state, fluxes, mask = update(PIECEWISE_PARABOLIC)
    donor_state, _, donor_mask = update(DONOR_CELL)
    assert not np.any(donor_mask)
    if riemann_solver == HLLC_EINFELDT:
        assert mask[face - 1] and mask[face]
        return
    assert not np.any(mask)
    np.testing.assert_allclose(fluxes[density_index, face], 0.0083, atol=1e-4)
    np.testing.assert_allclose(new_state[density_index, face], 0.0109, atol=1e-4)
    np.testing.assert_allclose(donor_state[density_index, face], 0.0141, atol=1e-4)


# -------------------------------------------------------------
# ================= ↑ Known limitation (D13) ↑ ================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ===================== ↓ Convergence ↓ =======================
# -------------------------------------------------------------


def _density_wave_error(num_cells, reconstruction):
    """The L1 error of the density of a sine wave advected once through a periodic 1D box (VL2, HLLC)."""
    config = SimulationConfig(
        dimensionality=1,
        box_size=1.0,
        num_cells=num_cells,
        solver_mode=FINITE_VOLUME,
        solver_config=FVSolverConfig(
            time_integrator=VL2, riemann_solver=HLLC, reconstruction=reconstruction, limiter=VAN_LEER
        ),
        boundary_settings=_PERIODIC,
        progress_bar=False,
    )
    registered_variables = get_registered_variables(config)
    x = (jnp.arange(num_cells) + 0.5) / num_cells
    density = 1.0 + 0.2 * jnp.sin(2.0 * jnp.pi * x)
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=density,
        velocity_x=jnp.ones(num_cells),
        gas_pressure=jnp.ones(num_cells),
    )
    config = finalize_config(config, state.shape)
    params = SimulationParams(t_end=1.0, gamma=5.0 / 3.0, C_cfl=0.4)
    final = time_integration(state, config, params, registered_variables)
    return float(jnp.mean(jnp.abs(final[registered_variables.density_index] - density)))


def test_ppm_converges_at_second_order():
    """The advected density wave converges at second order (2.04, 2.01 measured for 32 -> 64 -> 128 cells; the VL2
    time integration bounds the order), with less than a third of PLM's error (PLM clips the extrema)."""
    resolutions = (32, 64, 128)
    errors = [_density_wave_error(num_cells, PIECEWISE_PARABOLIC) for num_cells in resolutions]
    orders = [np.log2(coarse / fine) for coarse, fine in zip(errors[:-1], errors[1:])]
    print(f"PPM L1 errors {errors}, orders {orders}")
    assert all(order > 1.9 for order in orders)
    plm_error = _density_wave_error(resolutions[0], PIECEWISE_LINEAR)
    print(f"PLM L1 error at {resolutions[0]} cells {plm_error:.3e}")
    assert errors[0] < plm_error / 3.0


def _sod_density_error(num_cells, reconstruction):
    """The L1 error of the density of the Sod shock tube (VL2, HLLC) against the exact solution."""
    config = SimulationConfig(
        dimensionality=1,
        num_cells=num_cells,
        solver_mode=FINITE_VOLUME,
        solver_config=FVSolverConfig(
            time_integrator=VL2, riemann_solver=HLLC, reconstruction=reconstruction, limiter=VAN_LEER
        ),
        progress_bar=False,
    )
    registered_variables = get_registered_variables(config)
    state, config, params = setup_sod_shock_tube(
        config, registered_variables, SimulationParams(), get_helper_data(config)
    )
    assert config.num_ghost_cells == (3 if reconstruction == PIECEWISE_PARABOLIC else 2)
    final = time_integration(state, config, params, registered_variables)
    exact = sod_shock_tube_solution(config, registered_variables, params, get_helper_data(config))
    density_index = registered_variables.density_index
    return float(jnp.mean(jnp.abs(final[density_index] - exact[density_index])))


def test_ppm_shock_tube_not_worse_than_plm():
    """On the Sod shock tube (128 cells) PPM's L1 density error is not larger than PLM's (4.31e-3 vs 4.73e-3)."""
    ppm_error = _sod_density_error(128, PIECEWISE_PARABOLIC)
    plm_error = _sod_density_error(128, PIECEWISE_LINEAR)
    print(f"Sod L1 density error: PPM {ppm_error:.3e}, PLM {plm_error:.3e}")
    assert ppm_error <= plm_error


# -------------------------------------------------------------
# ===================== ↑ Convergence ↑ =======================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ==================== ↓ Configuration ↓ ======================
# -------------------------------------------------------------


def _finalized(solver_config, boundary=_OPEN, mhd=False, **kwargs):
    """A finalized 3D 8^3 configuration with ``solver_config``."""
    config = SimulationConfig(
        dimensionality=3,
        mhd=mhd,
        num_cells=8,
        box_size=1.0,
        solver_mode=FINITE_VOLUME,
        solver_config=solver_config,
        boundary_settings=BoundarySettings(boundary, boundary, boundary),
        **kwargs,
    )
    registered_variables = get_registered_variables(config)
    return finalize_config(config, (registered_variables.num_vars, 8, 8, 8))


@pytest.mark.parametrize("boundary", ["open", "diode"])
def test_finalize_sets_three_ghost_cells(boundary):
    """PPM carries three ghost layers (PLM two); a larger number set by the caller is kept."""
    config = _finalized(_PPM_SOLVER, _BOUNDARIES[boundary])
    assert config.boundary_handling == GHOST_CELLS and config.num_ghost_cells == 3
    assert _finalized(_PPM_SOLVER._replace(reconstruction=PIECEWISE_LINEAR), _BOUNDARIES[boundary]).num_ghost_cells == 2
    assert _finalized(_PPM_SOLVER, _BOUNDARIES[boundary], num_ghost_cells=5).num_ghost_cells == 5
    assert _finalized(_PPM_SOLVER, _BOUNDARIES[boundary], num_ghost_cells=2).num_ghost_cells == 3


def test_finalize_names_the_reconstruction_truthfully(capsys):
    """With the default limiter ``finalize_config`` announces the van Leer PLM limiter for PLM, and nothing for PPM,
    which reads no limiter (as the fork, where PPM was a limiter value)."""
    for reconstruction, announced in ((PIECEWISE_LINEAR, True), (PIECEWISE_PARABOLIC, False)):
        default_limiter = FVSolverConfig(time_integrator=VL2, riemann_solver=HLLC, reconstruction=reconstruction)
        config = _finalized(default_limiter)
        assert config.solver_config.limiter == VAN_LEER
        assert ("VAN_LEER (AthenaPK PLM) limiter" in capsys.readouterr().out) == announced


def test_finalize_periodic_box_rolls():
    """A periodic box runs on the periodic-roll layout without ghost cells, as with PLM."""
    config = _finalized(_PPM_SOLVER, _PERIODIC)
    assert config.boundary_handling == PERIODIC_ROLL and config.num_ghost_cells == 0


def test_finalize_allows_glm_mhd():
    """PPM with GLM MHD (HLLD), as in the fork."""
    config = _finalized(
        FVSolverConfig(time_integrator=VL2, riemann_solver=HLLD, reconstruction=PIECEWISE_PARABOLIC), mhd=True
    )
    assert config.solver_config.reconstruction == PIECEWISE_PARABOLIC and config.num_ghost_cells == 3


@pytest.mark.parametrize("time_integrator", [RK2_SSP, MUSCL_HANCOCK], ids=["RK2_SSP", "MUSCL_HANCOCK"])
def test_finalize_rejects_other_integrators(time_integrator):
    """PPM is the VL2 corrector's only, as in the fork."""
    with pytest.raises(ValueError, match="only available with the VL2"):
        _finalized(_PPM_SOLVER._replace(time_integrator=time_integrator, first_order_flux_correction=False))


def test_finalize_rejects_constrained_transport():
    """PPM is not tested with the VL2 constrained transport (an upstream scheme the fork did not have)."""
    solver_config = FVSolverConfig(
        time_integrator=VL2,
        riemann_solver=HLLD,
        reconstruction=PIECEWISE_PARABOLIC,
        divergence_control=CONSTRAINED_TRANSPORT,
    )
    with pytest.raises(ValueError, match="CONSTRAINED_TRANSPORT"):
        _finalized(solver_config, _PERIODIC, mhd=True)


def test_finalize_rejects_lax_friedrichs():
    """As in AthenaPK (and the fork), the LLF solver of the VL2 scheme needs donor-cell reconstruction."""
    with pytest.raises(ValueError, match="LAX_FRIEDRICHS"):
        _finalized(_PPM_SOLVER._replace(riemann_solver=LAX_FRIEDRICHS, first_order_flux_correction=False))


@pytest.mark.parametrize("equation_of_state", [ISOTHERMAL, POLYTROPIC], ids=["isothermal", "polytropic"])
def test_finalize_rejects_a_barotropic_gas(equation_of_state):
    """PPM gives NaN states with a barotropic gas on strong problems (its flux correction reads the density only), and
    the fork had no barotropic VL2; PLM is allowed."""
    solver_config = _PPM_SOLVER._replace(riemann_solver=HLL)
    with pytest.raises(ValueError, match="PPM.*barotropic equation of state.*use PIECEWISE_LINEAR"):
        _finalized(solver_config, equation_of_state=equation_of_state)
    plm = _finalized(solver_config._replace(reconstruction=PIECEWISE_LINEAR), equation_of_state=equation_of_state)
    assert plm.equation_of_state == equation_of_state


def test_step_refuses_two_ghost_cells():
    """A VL2 step with PPM and only two ghost layers (a configuration not run through ``finalize_config``) raises
    instead of reading the opposite edge."""
    config = _finalized(_PPM_SOLVER)
    config = config._replace(num_ghost_cells=2)
    registered_variables = get_registered_variables(config)
    state = _pad(jnp.ones((registered_variables.num_vars, 8, 8, 8)), config)
    params = SimulationParams()
    with pytest.raises(ValueError, match="needs 3 ghost cells"):
        vl2_step(state, 1e-3, 5.0 / 3.0, config, params, get_helper_data(config), registered_variables)


def test_extra_ghost_cells_are_inert():
    """Four ghost layers give the interior of three to rounding (native, one fixed step; XLA's code for the other
    shape differs in the last bit): the scheme reads three."""
    states = []
    for num_ghost_cells in (3, 4):
        config = _finalized(
            _PPM_SOLVER,
            _OPEN,
            num_ghost_cells=num_ghost_cells,
            fixed_timestep=True,
            num_timesteps=1,
            progress_bar=False,
        )
        registered_variables = get_registered_variables(config)
        rng = np.random.default_rng(7)
        state = construct_primitive_state(
            config=config,
            registered_variables=registered_variables,
            density=jnp.asarray(1.0 + rng.uniform(size=(8, 8, 8))),
            velocity_x=jnp.asarray(rng.normal(size=(8, 8, 8))),
            velocity_y=jnp.asarray(rng.normal(size=(8, 8, 8))),
            velocity_z=jnp.asarray(rng.normal(size=(8, 8, 8))),
            gas_pressure=jnp.asarray(1.0 + rng.uniform(size=(8, 8, 8))),
        )
        states.append(np.asarray(time_integration(state, config, SimulationParams(t_end=1e-2), registered_variables)))
    assert _relative_difference(states[1], states[0]) < 1e-14


# -------------------------------------------------------------
# ==================== ↑ Configuration ↑ ======================
# -------------------------------------------------------------
