"""
The cooling module on the port (``port/PORT_SPEC.md`` D2, D3, D4, F6, F25; task M2).

* ``test_equals_main_*``: ``update_pressure_by_cooling`` and ``cooling_time_step_limit`` give bit for bit the fork's
  results (``make_golden_cooling.py main``, main checkout in a separate process) on the fixed model-B problems of
  ``_cooling_cases.py``: KI02 + GF12 with FUV heating (line of sight + disk, with and without the cached factor,
  slab, Jeans, none), uniform heating, implicit, tabulated, the CGOLS CIE curve; float32, three cases also float64;
  5 % of the cells start below the floor. The FUV gas columns are summed as on main here (``mains_column``:
  ``jnp.sum``); the port adds them in a fixed order, which moves the pressures by rounding (``PORT_SUM_ROUNDING``), and
  leaves out the ghost cells, which this state does not have (``test_fuv_gas_column.py``). The time-step limit reaches
  the step through ``source_time_step_limit`` with the same value. Bit for bit on the CPU, where the references
  were made; on other hardware XLA rounds differently, see ``GOLDEN_OFF_CPU``.
* ``test_upstream_options_*``: upstream's own curves and methods against upstream's module
  (``make_golden_cooling.py upstream``, 4096 cells). The port keeps the fork's rate formula (the cooling term with
  the precomputed density-convention prefactor, which model B and the Pallas kernel use), a few ulp from upstream's
  form in the rate. What that does to the result depends on the conditioning of the update (measured by the review
  of M2 on 160 000 cells, and here):

  - explicit: within a few ulp of the larger of the old and the new pressure; relative to the new pressure up to
    3.9e-4 in float32 (<= 7e-13 in float64) in single cells where ``T + dt * rate`` nearly cancels;
  - implicit, well conditioned (simple power law, or a step the resolution limiter shortens): within the stopping
    tolerance of the Newton iteration, <= 7.5e-6 (float32) / 1.6e-5 (float64) relative;
  - implicit on the piecewise curve: backward Euler has several roots on the falling branch and the safeguarded
    Newton picks between them, so in 0.1-0.8 % of the cells the result differs by factors up to ~900. Upstream
    alone does the same when the density moves by one ulp (stored as ``pressure_density_one_ulp_up``); the test
    checks that the port changes no more cells than that.

  Whole smooth runs (review): float32 <= 7e-6 of a variable's maximum, float64 explicit <= 1e-14, float64 implicit
  up to 2e-6. A run with upstream's default cooling is therefore reproduced to solver tolerance, not cell by cell
  (``port/PORT_SPEC.md``, principle 2, known exceptions).
* ``test_operator_check``: the model-B cooling operator variants agree as on main (``cgols_cooling_operator_check.py``):
  the fused Pallas kernel (interpret mode) equals the fork's kernel output bit for bit and the native update to 1e-4,
  the gradient through the Pallas dispatch the native one, the cached line-of-sight factor the uncached update, the
  tabulated integrator the converged sub-cycling (99 % of the cells within 2 %).
* ``test_operator_split_*``: a step with ``COOLING_OPERATOR_SPLIT`` is the evolve, then the cooling over the step
  with the FUV sources at the middle of the step, then ``g = p / (gamma - 1)``: finite differences (dual energy on)
  and VL2, native and Pallas (interpret mode; the fused cooling kernel is dispatched). A FUV luminosity that rises
  100-fold over the step tells the start, middle and end of the step apart. The operator-split update passes the
  grid spacing of the cooling-resolution limiter.
* ``test_operator_split_inside_the_step_retry``: every attempt of a retried step cools with its own step size.
* ``test_in_stage_cooling_*``: with ``COOLING_IN_RK_STAGES`` the cooling is a source of the stages, with the cell
  centres and ``params.step_start_time`` for the FUV field; with the operator split it is not. Given the primitive
  state of a stage, a cell the cooling leaves alone gets exactly no increment (upstream's reference subtraction).
* ``test_cooling_time_limit_*``: the cooling-time limit is the step of a run where it binds; the explicit-cooling
  limit of the estimators includes the heating tables (F25).
* ``test_fuv_cache_*``: ``prepare_step_params`` fills the line-of-sight cache once, the step reads it, and on a
  device mesh it is split like the state (also with ``runtime_debugging``); a run on four devices equals the
  one-device run.

    JAX_PLATFORMS=cpu python -m pytest pytests/port/test_cooling_port.py
"""

# general
import functools
import importlib
import os
import re
import sys

# testing
import pytest

# jax
import jax
import jax.numpy as jnp
from jax.extend import core as jax_core
from jax.sharding import AxisType, NamedSharding, PartitionSpec

# numerics
import numpy as np

# astronomix constants
from astronomix import (
    FINITE_DIFFERENCE,
    FINITE_VOLUME,
    LSRK4,
    NATIVE_JAX,
    OPEN_BOUNDARY,
    PALLAS,
    PERIODIC_BOUNDARY,
    VL2,
)
from astronomix._modules._cooling.cooling_options import (
    COOLING_IN_RK_STAGES,
    COOLING_OPERATOR_SPLIT,
    EXPLICIT_COOLING,
    TABULATED_EXACT_COOLING,
)

# astronomix containers
from astronomix import (
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    FDSolverConfig,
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
    time_integration,
)
from astronomix._finite_difference._timestep import _apply_parabolic_and_source_limits
from astronomix._fluid_equations._equations import (
    conserved_state_from_primitive,
    primitive_state_from_conserved,
)
from astronomix._modules import _post_step_updates
from astronomix._modules._cooling import _cooling as cooling
from astronomix._modules._explicit_sources import explicit_sources, has_explicit_sources
from astronomix._modules._post_step_updates import has_post_step_updates, post_step_updates
from astronomix._modules._source_time_step_limits import has_source_time_step_limit, source_time_step_limit
from astronomix._pallas_helpers import pallas_mesh_context
from astronomix.data_classes.simulation_helper_data import _helper_data_requirements, get_helper_data
from astronomix.time_stepping import _step_params
from astronomix.time_stepping._step_params import _place_params_on_mesh, prepare_step_params

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "port", "e2e"))

import _cooling_cases as cases
from revert_fuv_column import revert_fuv_column
from make_golden_cooling import PALLAS_BLOCK_SHAPE

# the module (the package re-exports the function under the same name)
time_integration_module = importlib.import_module("astronomix.time_stepping.time_integration")

pytestmark = pytest.mark.x64

#: The cooling update of a state without ghost cells, with the signature of the fork's main.
update_without_ghost_cells = functools.partial(cooling.update_pressure_by_cooling, num_ghost_cells=0)

GOLDEN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden")
GOLDEN_MAIN = np.load(os.path.join(GOLDEN_DIR, "cooling_main.npz"))
GOLDEN_UPSTREAM = np.load(os.path.join(GOLDEN_DIR, "cooling_upstream.npz"))

DTYPES = {"f32": jnp.float32, "f64": jnp.float64}

#: Tolerances of the golden comparisons away from the CPU (the references were made on the CPU, where the comparison
#: is bit for bit): (relative tolerance, the fraction of cells allowed beyond it), two to four times what one H200
#: gave on 2026-12-22 (``port/gpu_diag``).
#:
#: - ``subcycled``: up to 32 forward-Euler sub-cycles of <= 1 % each, then a 12-pass bisection of the residual step;
#:   a different rounding of the transcendental functions (a few ulp per operation, some 10^2 operations) is not
#:   amplified by the sub-cycles, but a bisection decision can flip, which moves the result by up to 2^-12 of the
#:   residual step. Also the tabulated update, the fused kernel and the converged reference. Measured: float32 5.6e-5
#:   in one cell of ``cie`` and 5.4e-5 in one of ``b_uniform_heating``, <= 8.5e-6 elsewhere; float64 4.0e-14.
#: - ``implicit``: Newton stopping tolerance 1e-6, a 1-ulp change moves the result by up to ~1e-5 (see the upstream
#:   comparison); the KI02 curve with heating has several equilibria, where the root can change. Measured
#:   (float32): one of 1024 cells beyond 2e-5, with another root (0.67 off).
#: - ``limit``: min over the cells of a cooling time, a handful of smooth operations: 3 ulp (float32), 0 (float64);
#:   also the initial state, 2 ulp in float64.
GOLDEN_OFF_CPU = {
    "subcycled": {"f32": (2e-4, 0.0), "f64": (1.5e-13, 0.0)},
    "implicit": {"f32": (2e-5, 4 / 1024)},
    "limit": {"f32": (10 * 1.2e-7, 0.0), "f64": (8 * 2.3e-16, 0.0)},
}


#: What the port's order of summation of the gas columns changes in the pressures of the model-B cases, relative
#: (measured on the CPU: 4.0e-7 and 5.1e-16).
PORT_SUM_ROUNDING = {"f32": 8e-7, "f64": 2e-15}


def _assert_golden(actual, expected, kind, tag):
    """``actual`` equals the CPU reference ``expected``: bit for bit on the CPU, otherwise to the tolerance of
    ``GOLDEN_OFF_CPU[kind][tag]``."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    if jax.default_backend() == "cpu":
        np.testing.assert_array_equal(actual, expected)
        return
    rtol, fraction = GOLDEN_OFF_CPU[kind][tag]
    outside = ~np.isclose(actual, expected, rtol=rtol, atol=0.0)
    scale = np.where(expected == 0.0, 1.0, np.abs(expected)).astype(np.float64)
    largest = np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64)) / scale)
    assert outside.mean() <= fraction, (
        f"{outside.sum()} of {outside.size} values beyond {rtol:g} (relative), the largest difference is {largest:.2e}"
    )


def _kind(name):
    return "implicit" if name == "b_implicit" else "subcycled"


def _precision(tag):
    """The 64-bit setting of a case (the module runs with 64-bit floats)."""
    return jax.enable_x64(tag == "f64")


@pytest.fixture
def fresh_traces():
    """Clear JAX's trace caches around a test that monkeypatches a function the jitted integration calls."""
    jax.clear_caches()
    yield
    jax.clear_caches()


@pytest.fixture
def mains_column(monkeypatch):
    """A function that puts the column of the fork's main in place for the rest of the test."""
    for name in ("_gas_column", "fixed_order_sum"):  # restored after the test
        monkeypatch.setattr(cooling, name, getattr(cooling, name))
    jax.clear_caches()

    def put_back():
        revert_fuv_column()
        jax.clear_caches()

    yield put_back
    jax.clear_caches()


def _exact_callback(record, *values):
    """``jax.debug.callback`` with the floats sent as the bits of their float64 value (see ``test_step_hooks.py``:
    the 64-bit setting is local to the thread, and XLA:CPU may run a callback on another thread)."""
    is_float = tuple(bool(jnp.issubdtype(jnp.result_type(value), jnp.floating)) for value in values)
    encoded = tuple(
        jax.lax.bitcast_convert_type(jnp.asarray(value, jnp.float64), jnp.uint32) if floating else jnp.asarray(value)
        for value, floating in zip(values, is_float)
    )

    def decode(*host_values):
        record(
            *(
                np.asarray(value, np.uint32).view(np.float64).item() if floating else np.asarray(value).item()
                for value, floating in zip(host_values, is_float)
            )
        )

    jax.debug.callback(decode, *encoded, ordered=True)


# -------------------------------------------------------------
# ================== golden: the fork's main ==================
# -------------------------------------------------------------


def test_golden_records_the_main_commit():
    commit = str(GOLDEN_MAIN["meta/commit"])
    assert re.fullmatch(r"[0-9a-f]{40}", commit)
    assert str(GOLDEN_MAIN["meta/library_path"]).endswith("astronomix")


_MODEL_B_PARAMETERS = [(name, "f32") for name in cases.MODEL_B_CASES] + [(name, "f64") for name in cases.X64_CASES]


@pytest.mark.parametrize("name, tag", _MODEL_B_PARAMETERS, ids=[f"{n}-{t}" for n, t in _MODEL_B_PARAMETERS])
def test_equals_main_update_pressure_by_cooling(mains_column, name, tag):
    """Bit for bit the fork's pressure after one cooling update (same code, same XLA, same CPU) with the gas columns
    summed as on main; to rounding with the port's sum. The state has cells below the floor."""
    if jax.default_backend() == "cpu":
        with _precision(tag):
            _, pressure = cases.evaluate_model_b_case(name, DTYPES[tag], update_without_ghost_cells)
        np.testing.assert_allclose(pressure, GOLDEN_MAIN[f"{name}/{tag}/pressure"], rtol=PORT_SUM_ROUNDING[tag])
    mains_column()
    with _precision(tag):
        state, pressure = cases.evaluate_model_b_case(name, DTYPES[tag], update_without_ghost_cells)
    _assert_golden(state, GOLDEN_MAIN[f"{name}/{tag}/state"], "limit", tag)
    _assert_golden(pressure, GOLDEN_MAIN[f"{name}/{tag}/pressure"], _kind(name), tag)
    assert np.any(pressure != state[cases.REGISTRY.pressure_index])


_LIMIT_PARAMETERS = [(name, clamp, tag) for name, clamp in cases.LIMIT_CASES for tag in DTYPES]


@pytest.mark.parametrize(
    "name, clamp, tag", _LIMIT_PARAMETERS, ids=[f"{n}-clamp{int(c)}-{t}" for n, c, t in _LIMIT_PARAMETERS]
)
def test_equals_main_cooling_time_limit(name, clamp, tag):
    """The cooling-time limit equals the fork's, as the function and through ``source_time_step_limit`` of the
    time step (a ``SimulationConfig`` of the port)."""
    reference = GOLDEN_MAIN[f"limit/{name}/clamp{int(clamp)}/{tag}"]
    with _precision(tag):
        limit = cases.evaluate_limit_case(name, clamp, DTYPES[tag], cooling.cooling_time_step_limit)
        _assert_golden(limit, reference, "limit", tag)

        cooling_config, make_cooling_params = cases.model_b_case(name)
        config = SimulationConfig(
            dimensionality=3,
            cooling_config=cooling_config._replace(cooling_timestep_limit=True),
            positivity_config=PositivityConfig(clamp_in_estimates=clamp),
        )
        registered_variables = get_registered_variables(config)
        assert (registered_variables.density_index, registered_variables.pressure_index) == (0, 4)
        assert has_source_time_step_limit(config)
        cooling_params = make_cooling_params(cases.cell_centers(DTYPES[tag]))
        params = SimulationParams(
            gamma=cases.GAMMA, cooling_params=cooling_params, minimum_density=1e5, minimum_pressure=1e-6
        )
        state = cases.model_b_state(cooling_params, DTYPES[tag])
        hook_limit = source_time_step_limit(state, cases.TIME, config, params, None, registered_variables)
    _assert_golden(hook_limit, reference, "limit", tag)


def test_main_clamp_case_differs():
    """The clamp of ``clamp_in_estimates`` acts on the fixed state (so the clamp cases test something)."""
    assert GOLDEN_MAIN["limit/b_fuv_los/clamp1/f32"] != GOLDEN_MAIN["limit/b_fuv_los/clamp0/f32"]


# -------------------------------------------------------------
# ================ upstream's own cooling options ==============
# -------------------------------------------------------------

#: The cases of upstream's options by the conditioning of the update (see the module docstring).
UPSTREAM_EXPLICIT = ("piecewise_explicit", "piecewise_explicit_cap", "simple_explicit")
UPSTREAM_IMPLICIT_WELL_CONDITIONED = ("simple_implicit_heating", "piecewise_implicit_limiter")
UPSTREAM_IMPLICIT_ILL_CONDITIONED = ("piecewise_implicit", "piecewise_implicit_clamp", "piecewise_implicit_heating")

#: The stopping tolerance of upstream's Newton iteration is 1e-6 relative; a few-ulp change of the rate moves the
#: result by up to 1.6e-5 (float64, review of M2). Used for the implicit cases.
NEWTON_TOLERANCE = 2e-5

#: Explicit cases: the change in units of the rounding of the larger of the old and the new pressure, on the CPU
#: (measured: 1) and elsewhere (2.8 on one H200, 2026-12-22).
EXPLICIT_ULPS = 4
EXPLICIT_ULPS_OFF_CPU = 8


def test_upstream_cases_cover_every_option_set():
    classified = UPSTREAM_EXPLICIT + UPSTREAM_IMPLICIT_WELL_CONDITIONED + UPSTREAM_IMPLICIT_ILL_CONDITIONED
    assert sorted(classified) == sorted(cases.UPSTREAM_CASES)


def _decided_at_the_floor(name, tag, state, pressure, reference):
    """
    The cells that one of two results of an implicit update leaves at their old temperature and the other puts on the
    floor.

    The piecewise curve of these cases starts at the floor temperature (``10**-4``, zero below), so a cell that cools
    past it ends on that edge. Upstream's default floor discards the whole update of a cell unless it ends above the
    floor. Whether ``10**-4`` comes out above ``1e-4`` therefore decides between the old temperature and the floor for
    11 % of the cells: on the CPU the two are equal and the cells keep their temperature; where the power is one ulp
    larger they cool to the floor. On one H200 (2026-12-22) it is: 457 cells beyond the tolerance (409 with heating),
    of which 449 (403) are these, the other 8 (6) within what upstream changes under one ulp. Upstream's module on the
    same GPU has 459 (413); moving the table by one ulp on the CPU gives 453 (412). Model B has the hard floor
    (``COOLING_FLOOR_CLIP``), where the edge does not matter, as here with ``clamp_to_floor``.
    """
    _, cooling_params, _ = cases.upstream_case(name)
    with _precision(tag):
        floor = np.asarray(
            cooling.get_pressure_from_temperature(
                jnp.asarray(state[cases.REGISTRY.density_index]),
                cooling_params.floor_temperature,
                cooling_params.hydrogen_mass_fraction,
                cooling_params.metal_mass_fraction,
            )
        )
    initial = state[cases.REGISTRY.pressure_index]

    def kept(result):
        return np.isclose(result, initial, rtol=1e-6, atol=0.0)

    def on_floor(result):
        return np.isclose(result, floor, rtol=NEWTON_TOLERANCE, atol=0.0)

    return (kept(pressure) & on_floor(reference)) | (on_floor(pressure) & kept(reference))


@pytest.mark.parametrize("tag", DTYPES)
@pytest.mark.parametrize("name", cases.UPSTREAM_CASES)
def test_upstream_options_keep_upstream_results(name, tag):
    """Upstream's curves and methods against upstream's module (CPU references): the explicit update within a few
    ulp of the larger of the old and new pressure; a well-conditioned implicit update within the Newton tolerance;
    on the ill-conditioned implicit piecewise curve, 99 % of the cells within the Newton tolerance and no more cells
    beyond it than upstream itself changes when every density moves by one ulp (twice as many plus 8, for the
    scatter of the count). Off the CPU the cells of ``_decided_at_the_floor`` are left out of the last rule."""
    with _precision(tag):
        state, pressure = cases.evaluate_upstream_case(name, DTYPES[tag], cooling.update_pressure_by_cooling)
    if jax.default_backend() == "cpu":
        np.testing.assert_array_equal(state, GOLDEN_UPSTREAM[f"state/{tag}"])
    reference = GOLDEN_UPSTREAM[f"{name}/{tag}/pressure"]
    upstream_moved = GOLDEN_UPSTREAM[f"{name}/{tag}/pressure_density_one_ulp_up"]
    initial = state[cases.REGISTRY.pressure_index]
    assert np.all(np.isfinite(pressure))
    relative = np.abs(pressure / reference - 1.0)
    upstream_relative = np.abs(upstream_moved / reference - 1.0)

    if name in UPSTREAM_EXPLICIT:
        unit = np.finfo(pressure.dtype).eps * np.maximum(np.abs(initial), np.abs(reference))
        ulps = EXPLICIT_ULPS if jax.default_backend() == "cpu" else EXPLICIT_ULPS_OFF_CPU
        largest = np.max(np.abs(pressure - reference) / unit)
        assert largest <= ulps, f"{largest:.2f} ulp of the larger pressure"
    elif name in UPSTREAM_IMPLICIT_WELL_CONDITIONED:
        assert upstream_relative.max() <= NEWTON_TOLERANCE, "upstream is well conditioned here"
        assert relative.max() <= NEWTON_TOLERANCE, f"{relative.max():.2e}"  # 1.3e-6 on one H200 (2026-12-22)
    else:
        upstream_beyond = (upstream_relative > NEWTON_TOLERANCE).sum()
        assert upstream_beyond > 0, "upstream's own update is ill-conditioned on this case"
        differs = relative > NEWTON_TOLERANCE
        at_the_floor = _decided_at_the_floor(name, tag, state, pressure, reference)
        if jax.default_backend() != "cpu":
            differs &= ~at_the_floor
        message = (
            f"{differs.sum()} of {differs.size} cells differ by more than {NEWTON_TOLERANCE:g} (largest "
            f"{np.max(relative, where=differs, initial=0.0):.2e}), upstream moved by one ulp: {upstream_beyond}; "
            f"{at_the_floor.sum()} cells decided at the floor"
        )
        assert differs.mean() <= 0.01, message
        assert differs.sum() <= 2 * upstream_beyond + 8, message


# -------------------------------------------------------------
# ==================== the operator check =====================
# -------------------------------------------------------------


def _relative(new, reference):
    new, reference = np.asarray(new, np.float64), np.asarray(reference, np.float64)
    return np.abs(new - reference) / np.abs(reference)


def _num_pallas_calls(function, argument):
    """The number of ``pallas_call`` primitives in the program of ``function`` (at any depth)."""

    def count(jaxpr):
        calls = 0
        for equation in jaxpr.eqns:
            if equation.primitive.name == "pallas_call":
                calls += 1  # not the jaxpr of the kernel itself, which is a parameter of the call
                continue
            for value in equation.params.values():
                for inner in value if isinstance(value, (tuple, list)) else (value,):
                    if isinstance(inner, jax_core.ClosedJaxpr):
                        calls += count(inner.jaxpr)
                    elif isinstance(inner, jax_core.Jaxpr):
                        calls += count(inner)
        return calls

    return count(jax.make_jaxpr(function)(argument).jaxpr)


@pytest.mark.slow
def test_operator_check_reference_subcycles(mains_column):
    """The converged reference of the operator check (20000 sub-cycles of 0.1 %) equals the fork's."""
    from make_golden_cooling import operator_check_results

    mains_column()
    with jax.enable_x64(False):
        results = operator_check_results(update_without_ghost_cells)
    _assert_golden(results["operator/converged"], GOLDEN_MAIN["operator/converged"], "subcycled", "f32")


def test_operator_check(mains_column):
    """``cgols_cooling_operator_check.py`` on the model-B problem (float32, as in production), with the gas columns
    summed as on main."""
    mains_column()
    with jax.enable_x64(False):
        dtype = jnp.float32
        cooling_config, make_cooling_params = cases.model_b_case("b_fuv_los")
        centres = cases.cell_centers(dtype)
        cooling_params = make_cooling_params(centres)
        params = SimulationParams(gamma=cases.GAMMA, cooling_params=cooling_params)
        state = cases.model_b_state(cooling_params, dtype)
        native_backend = BackendConfig(backend=NATIVE_JAX)
        pallas_backend = BackendConfig(backend=PALLAS, pallas_interpret=True, pallas_block_shape=PALLAS_BLOCK_SHAPE)

        def pressure(config, backend_config, operator_params=params, input_state=state):
            return cooling.update_pressure_by_cooling(
                input_state,
                cases.REGISTRY,
                config,
                operator_params,
                cases.TIME_STEP,
                grid_spacing=cases.GRID_SPACING,
                helper_data=centres,
                time=cases.TIME,
                backend_config=backend_config,
                num_ghost_cells=0,
            )[cases.REGISTRY.pressure_index]

        reference = np.asarray(pressure(cooling_config, native_backend))
        _assert_golden(reference, GOLDEN_MAIN["b_fuv_los/f32/pressure"], "subcycled", "f32")

        # the fused kernel: the fork's output bit for bit, the native update to 1e-4
        pallas_config = cooling_config._replace(pallas_subcycling=True)
        result = np.asarray(pressure(pallas_config, pallas_backend))
        _assert_golden(result, GOLDEN_MAIN["operator/pallas"], "subcycled", "f32")
        assert _relative(result, reference).max() < 1e-4
        # the results above are the kernel's and the native loop's: one compiled kernel in the program of the first,
        # none in the second (their results can agree bit for bit, on an H200 they do)
        assert _num_pallas_calls(lambda input_state: pressure(pallas_config, pallas_backend, input_state=input_state),
                                 state) == 1
        assert _num_pallas_calls(lambda input_state: pressure(cooling_config, native_backend, input_state=input_state),
                                 state) == 0

        # reverse mode through the Pallas dispatch (native tangent rule)
        def gradient(config, backend_config):
            return jax.grad(lambda input_state: jnp.sum(pressure(config, backend_config, input_state=input_state)))(
                state
            )

        # (On this state the native gradient is NaN in 153 of 5120 entries, on the fork's main as well: cells at the
        # extremes of the range. The Pallas dispatch must give the same entries.)
        gradient_native = np.asarray(gradient(cooling_config, native_backend))
        gradient_pallas = np.asarray(gradient(pallas_config, pallas_backend))
        finite = np.isfinite(gradient_native)
        np.testing.assert_array_equal(np.isfinite(gradient_pallas), finite)
        assert finite.mean() > 0.95
        scale = np.max(np.abs(gradient_native[finite]))
        assert np.max(np.abs(gradient_pallas[finite] - gradient_native[finite])) / scale < 1e-5

        # the cached line-of-sight factor
        cached = params._replace(cooling_params=cases.with_cached_los_factor(cooling_params, centres))
        result = np.asarray(pressure(cooling_config._replace(cache_fuv_geometry=True), native_backend, cached))
        assert _relative(result, reference).max() < 1e-6

        # the tabulated exact integrator against the sub-cycled update converged in its sub-cycle size
        # compared where the cell starts at or above the floor, as in the operator check's states: in the cells
        # that start below it the two integrators differ by up to 100 % (identically on main: the result above is
        # main's bit for bit)
        converged = GOLDEN_MAIN["operator/converged"]
        temperature = cooling.get_temperature_from_pressure(
            state[cases.REGISTRY.density_index], state[cases.REGISTRY.pressure_index], cases.X_KI02, cases.Z_KI02
        )
        above_floor = np.asarray(temperature >= cooling_params.floor_temperature)
        tabulated = params._replace(cooling_params=cases.model_b_cooling_params(tabulated=True))
        result = np.asarray(pressure(cooling_config._replace(cooling_method=TABULATED_EXACT_COOLING), native_backend,
                                     tabulated))
        _assert_golden(result, GOLDEN_MAIN["b_tabulated/f32/pressure"], "subcycled", "f32")
        assert np.quantile(_relative(result, converged)[above_floor], 0.99) < 2e-2


# -------------------------------------------------------------
# ============ operator split: order, time, g, retry ============
# -------------------------------------------------------------

#: The step of the order tests, and the rise of the FUV luminosity over it (start, middle, end: 1, 50.5, 100).
ORDER_DT = 2e-4
NUM_BOX_CELLS = 8


def _box(solver, backend, with_cooling=True, num_cells=NUM_BOX_CELLS, dual_energy=True, boundary=PERIODIC_BOUNDARY,
         **options):
    """A model-B box of ``num_cells``^3 cells (dx = 10 kpc / 64) around the starburst: log-uniform densities
    0.1 .. 100 and temperatures 300 .. 10^6 times the floor, random velocities up to 50 km/s; model B's cooling
    (operator split, FUV line of sight + disk) unless ``with_cooling`` is False. Finite differences with the CGOLS
    numerics (LSRK4, positivity-preserving WENO, dual energy) or VL2. One fixed step of ``ORDER_DT`` unless
    ``options`` say otherwise.

    Returns:
        The primitive state, the finalized configuration, the parameters, the registered variables.
    """
    if solver == "fd":
        scheme = dict(
            solver_mode=FINITE_DIFFERENCE,
            solver_config=FDSolverConfig(
                time_integrator=LSRK4, weno_positivity_preserving=True, dual_energy=dual_energy
            ),
        )
    else:
        scheme = dict(solver_mode=FINITE_VOLUME, solver_config=FVSolverConfig(time_integrator=VL2))
    if backend == PALLAS:
        backend_config = BackendConfig(backend=PALLAS, pallas_interpret=True, pallas_block_shape=(4, 4, 4))
    else:
        backend_config = BackendConfig(backend=NATIVE_JAX)
    cooling_options = options.pop("cooling_options", {})
    if backend == PALLAS:
        cooling_options = dict(pallas_subcycling=True, **cooling_options)
    axis = BoundarySettings1D(boundary, boundary)
    settings = dict(
        dimensionality=3,
        num_cells=num_cells,
        box_size=num_cells * cases.GRID_SPACING,
        backend_config=backend_config,
        boundary_settings=BoundarySettings(axis, axis, axis),
        progress_bar=False,
        fixed_timestep=True,
        num_timesteps=1,
        **scheme,
    )
    if with_cooling:
        settings["cooling_config"] = cases.model_b_cooling_config(**cooling_options)
    settings.update(options)
    config = SimulationConfig(**settings)
    registered_variables = get_registered_variables(config)

    cooling_params = cases.model_b_cooling_params()
    source = cooling_params.fuv_source_params
    centre = 0.5 * num_cells * cases.GRID_SPACING
    luminosity = float(source.luminosity_values[2])
    cooling_params = cooling_params._replace(
        fuv_source_params=source._replace(
            source_positions=jnp.array([[centre, centre, centre]]),
            luminosity_times=jnp.array([0.0, ORDER_DT, 1.0]),
            luminosity_values=jnp.array([1.0, 100.0, 100.0]) * luminosity,
        )
    )
    rng = np.random.default_rng(3)
    shape = (num_cells,) * 3
    density = jnp.asarray(10.0 ** rng.uniform(-1.0, 2.0, shape))
    temperature = jnp.asarray(cooling_params.floor_temperature * 10.0 ** rng.uniform(2.5, 6.0, shape))
    velocities = [jnp.asarray(rng.uniform(-0.5, 0.5, shape)) for _ in range(3)]
    pressure = cooling.get_pressure_from_temperature(
        density, temperature, cooling_params.hydrogen_mass_fraction, cooling_params.metal_mass_fraction
    )
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=density,
        velocity_x=velocities[0],
        velocity_y=velocities[1],
        velocity_z=velocities[2],
        gas_pressure=pressure,
    )
    config = finalize_config(config, state.shape)
    params = SimulationParams(
        t_end=ORDER_DT, C_cfl=0.4, gamma=cases.GAMMA, minimum_density=1e-6, minimum_pressure=1e-10,
        cooling_params=cooling_params,
    )
    return state, config, params, registered_variables


def _helper_data(config):
    return get_helper_data(config, None, padded=True, requirements=_helper_data_requirements(config))


def _cool_and_resync(state, config, params, registered_variables, dt, time):
    """The operator-split update by hand: cooling over ``dt`` with the FUV sources at ``time``, then g."""
    cooled = cooling.update_pressure_by_cooling(
        state,
        registered_variables,
        config.cooling_config,
        params,
        dt,
        grid_spacing=config.grid_spacing,
        helper_data=_helper_data(config),
        time=time,
        backend_config=config.backend_config,
        num_ghost_cells=cooling.gas_column_ghost_cells(config),
    )
    if registered_variables.internal_energy_active:
        cooled = cooled.at[registered_variables.internal_energy_index].set(
            cooled[registered_variables.pressure_index] / (params.gamma - 1.0)
        )
    return cooled


def _largest_relative_difference(result, reference):
    """The largest difference of a variable, in units of that variable's largest magnitude (absolute for a variable
    that is zero everywhere)."""
    result, reference = np.asarray(result), np.asarray(reference)
    differences = []
    for index in range(reference.shape[0]):
        difference = np.max(np.abs(result[index] - reference[index]))
        scale = np.max(np.abs(reference[index]))
        differences.append(difference / scale if scale > 0 else difference)
    return max(differences)


#: Rounding of a run against the composition of its pieces (float64): the same operations, fused differently.
COMPOSITION_TOLERANCE = 1e-12


_ORDER_CASES = [("fd", NATIVE_JAX), ("vl2", NATIVE_JAX), ("fd", PALLAS), ("vl2", PALLAS)]


@pytest.mark.parametrize("solver, backend", _ORDER_CASES, ids=["fd", "vl2", "fd-pallas", "vl2-pallas"])
def test_operator_split_is_evolve_then_cooling_at_mid_step(solver, backend):
    """One step with operator-split cooling = the evolve without cooling, then the cooling over the step at the
    middle of the step, then g = p / (gamma - 1) (finite differences: dual energy on). Cooling before the evolve, or
    at the start or the end of the step (the FUV luminosity rises 100-fold over the step), does not match."""
    state, config, params, registered_variables = _box(solver, backend)
    assert has_post_step_updates(config) and not has_explicit_sources(config)
    final = time_integration(state, config, params, registered_variables)

    _, plain_config, _, _ = _box(solver, backend, with_cooling=False)
    evolved = time_integration(state, plain_config, params, registered_variables)
    expected = _cool_and_resync(evolved, config, params, registered_variables, ORDER_DT, 0.5 * ORDER_DT)
    assert _largest_relative_difference(final, expected) <= COMPOSITION_TOLERANCE

    if registered_variables.internal_energy_active:
        g = registered_variables.internal_energy_index
        np.testing.assert_array_equal(
            np.asarray(final[g]), np.asarray(final[registered_variables.pressure_index] / (params.gamma - 1.0))
        )
        # without the resync g would keep the advected, uncooled value
        assert np.any(np.asarray(evolved[g]) != np.asarray(final[g]))

    # the alternatives are far from it
    for time in (0.0, ORDER_DT):
        other = _cool_and_resync(evolved, config, params, registered_variables, ORDER_DT, time)
        assert _largest_relative_difference(other, expected) > 1e-6
    cooled_first = _cool_and_resync(state, config, params, registered_variables, ORDER_DT, 0.5 * ORDER_DT)
    before = time_integration(cooled_first, plain_config, params, registered_variables)
    assert _largest_relative_difference(before, expected) > 1e-6


@pytest.mark.parametrize("solver", ["fd", "vl2"])
def test_operator_split_pallas_equals_native(solver, monkeypatch, fresh_traces):
    """The Pallas run (interpret mode: fused stages and the fused cooling kernel) equals the native run to rounding
    (the kernel rounds differently from the native sub-cycle loop). The Pallas run dispatches the fused cooling
    kernel (traced once, on the padded field of a step), the native run does not."""
    kernel_calls = []
    kernel = cooling.update_temperature_subcycled_pallas

    def recording_kernel(density, *arguments):
        kernel_calls.append(density.shape)
        return kernel(density, *arguments)

    monkeypatch.setattr(cooling, "update_temperature_subcycled_pallas", recording_kernel)
    finals = []
    calls = {}
    for backend in (NATIVE_JAX, PALLAS):
        kernel_calls.clear()
        state, config, params, registered_variables = _box(solver, backend)
        finals.append(time_integration(state, config, params, registered_variables))
        calls[backend] = list(kernel_calls)
    assert calls[NATIVE_JAX] == []
    assert calls[PALLAS] == [state.shape[1:]]
    assert _largest_relative_difference(finals[1], finals[0]) <= 1e-9


def test_operator_split_passes_the_grid_spacing():
    """With a cooling-resolution limiter (``resolution_limiter_alpha`` > 0) the operator-split update equals the
    cooling with the grid spacing of the run, which differs from the cooling without the limiter."""
    state, config, params, registered_variables = _box("fd", NATIVE_JAX)
    params = params._replace(cooling_params=params.cooling_params._replace(resolution_limiter_alpha=4.0))
    helper_data = _helper_data(config)

    def cooled(grid_spacing):
        return cooling.update_pressure_by_cooling(
            state, registered_variables, config.cooling_config, params, ORDER_DT, grid_spacing=grid_spacing,
            helper_data=helper_data, time=0.5 * ORDER_DT, num_ghost_cells=cooling.gas_column_ghost_cells(config),
        )[registered_variables.pressure_index]

    result = post_step_updates(state, ORDER_DT, config, params, helper_data, registered_variables, 0.5 * ORDER_DT)
    np.testing.assert_array_equal(np.asarray(result[registered_variables.pressure_index]),
                                  np.asarray(cooled(config.grid_spacing)))
    assert np.any(np.asarray(cooled(config.grid_spacing)) != np.asarray(cooled(0.0))), "the limiter acts"


def test_operator_split_inside_the_step_retry(monkeypatch, fresh_traces):
    """With the step retry every attempt (also a repeated one at half the step) is cooled with its own step size at
    its own middle; only the accepted attempt's result goes on."""
    evolve_records = []
    cooling_records = []

    def wrap_evolve(evolve):
        def recording_evolve(state, dt, gamma, config, params, *rest):
            _exact_callback(lambda start, step: evolve_records.append((start, step)), params.step_start_time, dt)
            return evolve(state, dt, gamma, config, params, *rest)

        return recording_evolve

    update = _post_step_updates.update_pressure_by_cooling

    def recording_update(state, registered_variables, cooling_config, params, time_step, **keywords):
        _exact_callback(lambda step, time: cooling_records.append((step, time)), time_step, keywords["time"])
        return update(state, registered_variables, cooling_config, params, time_step, **keywords)

    monkeypatch.setattr(
        time_integration_module, "_evolve_state_fd", wrap_evolve(time_integration_module._evolve_state_fd)
    )
    monkeypatch.setattr(_post_step_updates, "update_pressure_by_cooling", recording_update)

    # the double rarefaction of test_step_hooks.py at C_cfl 2.5 (oversized steps), with operator-split cooling
    num_cells = 128
    cooling_config, cooling_params, _ = cases.upstream_case("piecewise_implicit")
    config = SimulationConfig(
        dimensionality=1,
        num_cells=num_cells,
        backend_config=BackendConfig(backend=NATIVE_JAX),
        boundary_settings=BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY),
        solver_config=FDSolverConfig(weno_positivity_preserving=True),
        positivity_config=PositivityConfig(step_retry=True),
        cooling_config=cooling_config._replace(cooling_placement=COOLING_OPERATOR_SPLIT),
    )
    registered_variables = get_registered_variables(config)
    x = (jnp.arange(num_cells) + 0.5) / num_cells
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=jnp.ones_like(x),
        velocity_x=jnp.where(x < 0.5, -3.7, 3.7),
        gas_pressure=jnp.full_like(x, 0.4),
    )
    config = finalize_config(config, state.shape)
    params = SimulationParams(t_end=0.02, gamma=1.4, C_cfl=2.5, cooling_params=cooling_params)
    final = time_integration(state, config, params, registered_variables)
    jax.effects_barrier()
    assert np.all(np.isfinite(np.asarray(final)))

    starts = [start for start, _ in evolve_records]
    assert len(set(starts)) < len(starts), "some step was retried"
    assert len(cooling_records) == len(evolve_records)
    for (start, step), (cooling_step, cooling_time) in zip(evolve_records, cooling_records):
        assert cooling_step == step
        assert cooling_time == pytest.approx(start + 0.5 * step, rel=1e-12)


# -------------------------------------------------------------
# ===================== in-stage cooling ======================
# -------------------------------------------------------------


def test_in_stage_cooling_reads_the_start_time_and_the_cell_centres():
    """With ``COOLING_IN_RK_STAGES`` the cooling increment of ``explicit_sources`` is the cooling of the stage state
    with the FUV sources at ``params.step_start_time`` (the cell centres from the helper data); with the operator
    split the stages add no cooling."""
    state, config, params, registered_variables = _box(
        "fd", NATIVE_JAX, dual_energy=False, cooling_options=dict(cooling_placement=COOLING_IN_RK_STAGES)
    )
    assert has_explicit_sources(config) and not has_post_step_updates(config)
    helper_data = _helper_data(config)
    conserved = conserved_state_from_primitive(state, params.gamma, config, registered_variables)

    increments = {}
    for start in (0.0, 0.5 * ORDER_DT):
        step_params = params._replace(step_start_time=start)
        increments[start] = explicit_sources(
            conserved, ORDER_DT, params.gamma, config, step_params, helper_data, registered_variables
        )
        cooled = cooling.update_pressure_by_cooling(
            state, registered_variables, config.cooling_config, step_params, ORDER_DT,
            grid_spacing=config.grid_spacing, helper_data=helper_data, time=start,
            num_ghost_cells=cooling.gas_column_ghost_cells(config),
        )
        expected = conserved_state_from_primitive(cooled, params.gamma, config, registered_variables) - conserved
        assert _largest_relative_difference(increments[start], expected) <= 1e-12
    assert _largest_relative_difference(increments[0.0], increments[0.5 * ORDER_DT]) > 1e-6

    _, split_config, _, _ = _box("fd", NATIVE_JAX, dual_energy=False)
    assert not has_explicit_sources(split_config)


def test_in_stage_cooling_increment_is_from_the_stage_primitives():
    """A finite-volume stage hands ``explicit_sources`` its conserved state and the primitive state converted from
    it. The cooling increment is then the difference of two conversions from primitives (upstream's reference
    state, so that a cell the cooling leaves alone receives nothing): it does not depend on the conserved state
    passed along. Here the conserved state is moved by 1e-3 in every entry: the increment stays bit for bit the
    same, and it is conserved(cooled) - conserved(stage primitives)."""
    cooling_config, cooling_params, _ = cases.upstream_case("piecewise_implicit")
    assert cooling_config.cooling_placement == COOLING_IN_RK_STAGES
    with jax.enable_x64(False):
        config = SimulationConfig(
            dimensionality=3,
            num_cells=8,
            solver_mode=FINITE_VOLUME,
            solver_config=FVSolverConfig(time_integrator=VL2),
            backend_config=BackendConfig(backend=NATIVE_JAX),
            cooling_config=cooling_config,
        )
        registered_variables = get_registered_variables(config)
        rng = np.random.default_rng(5)
        shape = (8, 8, 8)
        density = jnp.asarray(10.0 ** rng.uniform(-1.0, 3.0, shape), jnp.float32)
        temperature = jnp.asarray(10.0 ** rng.uniform(-6.0, 0.5, shape), jnp.float32)
        velocities = [jnp.asarray(rng.uniform(-3.0, 3.0, shape), jnp.float32) for _ in range(3)]
        state = construct_primitive_state(
            config=config,
            registered_variables=registered_variables,
            density=density,
            velocity_x=velocities[0],
            velocity_y=velocities[1],
            velocity_z=velocities[2],
            gas_pressure=cooling.get_pressure_from_temperature(density, temperature, 0.7, 0.02),
        )
        config = finalize_config(config, state.shape)
        params = SimulationParams(gamma=cases.GAMMA, cooling_params=cooling_params)
        conserved = conserved_state_from_primitive(state, params.gamma, config, registered_variables)
        stage_primitive = primitive_state_from_conserved(conserved, params.gamma, config, registered_variables)

        def increment(conserved_state):
            return np.asarray(
                explicit_sources(
                    conserved_state, 0.05, params.gamma, config, params, None, registered_variables,
                    primitive_state=stage_primitive,
                )
            )

        unmoved, moved = increment(conserved), increment(conserved * (1.0 + 1e-3))
        cooled = cooling.update_pressure_by_cooling(
            stage_primitive, registered_variables, config.cooling_config, params, 0.05, grid_spacing=config.grid_spacing
        )
        expected = np.asarray(
            conserved_state_from_primitive(cooled, params.gamma, config, registered_variables)
            - conserved_state_from_primitive(stage_primitive, params.gamma, config, registered_variables)
        )
    np.testing.assert_array_equal(moved, unmoved)
    energy = registered_variables.pressure_index
    assert np.any(unmoved[energy] != 0.0)
    scale = np.max(np.abs(np.asarray(conserved[energy])))
    assert np.max(np.abs(unmoved[energy] - expected[energy])) <= 1e-6 * scale


# -------------------------------------------------------------
# ==================== time-step limits =======================
# -------------------------------------------------------------


def test_cooling_time_limit_is_the_step(monkeypatch, fresh_traces):
    """Where the cooling-time limit binds, it is the step the run takes (first step: the limit of the initial state),
    and it is not applied with a fixed time step."""
    records = []

    def wrap_evolve(evolve):
        def recording_evolve(state, dt, gamma, config, params, *rest):
            _exact_callback(records.append, dt)
            return evolve(state, dt, gamma, config, params, *rest)

        return recording_evolve

    monkeypatch.setattr(
        time_integration_module, "_evolve_state_fd", wrap_evolve(time_integration_module._evolve_state_fd)
    )
    state, config, params, registered_variables = _box(
        "fd", NATIVE_JAX, fixed_timestep=False, cooling_options=dict(cooling_timestep_limit=True)
    )
    params = params._replace(
        t_end=1.0, cooling_params=params.cooling_params._replace(max_thermal_energy_fraction=1e-3)
    )
    limit = float(cooling.cooling_time_step_limit(state, config, params, registered_variables))
    cfl_step = float(
        time_integration_module._cfl_time_step_fd_hydro(
            state, config.grid_spacing, params.dt_max, params.gamma, config, params, registered_variables, params.C_cfl
        )
    )
    assert limit < 0.5 * cfl_step
    params = params._replace(t_end=2.5 * limit)
    time_integration(state, config, params, registered_variables)
    jax.effects_barrier()
    assert records[0] == limit
    assert len(records) >= 3

    records.clear()
    fixed_config = config._replace(fixed_timestep=True, num_timesteps=1)
    time_integration(state, fixed_config, params, registered_variables)
    jax.effects_barrier()
    assert records == [params.t_end]


def test_explicit_cooling_limit_includes_the_heating_tables():
    """F25: the explicit-cooling limit of the estimators uses the net rate with the temperature-dependent heating
    factor (the empty default tables: constant heating)."""
    cooling_params = cases.model_b_cooling_params(fuv=False)
    config = SimulationConfig(
        dimensionality=3,
        cooling_config=cases.model_b_cooling_config(
            cooling_method=EXPLICIT_COOLING, fuv_point_source_heating=False, fuv_disk_source=False
        ),
    )
    registered_variables = get_registered_variables(config)
    params = SimulationParams(gamma=cases.GAMMA, cooling_params=cooling_params)
    state = cases.model_b_state(cooling_params, jnp.float64)
    C_cfl = 0.4

    def expected(tables):
        density, pressure = state[0], state[4]
        temperature = jnp.maximum(
            cooling.get_temperature_from_pressure(
                density, pressure, cooling_params.hydrogen_mass_fraction, cooling_params.metal_mass_fraction
            ),
            cooling_params.floor_temperature,
        )
        rate = cooling.dtemperature_dt(
            density, temperature, cooling_params.hydrogen_mass_fraction, cooling_params.metal_mass_fraction,
            cases.GAMMA, config.cooling_config.cooling_curve_config, cooling_params.cooling_curve_params,
            heating_rate=cooling_params.heating_rate,
            **(dict(heating_log10_T_table=cooling_params.heating_log10_T_table,
                    heating_factor_table=cooling_params.heating_factor_table) if tables else {}),
        )
        return float(C_cfl * jnp.min(temperature / (jnp.abs(rate) + jnp.finfo(temperature.dtype).tiny)))

    limit = float(
        _apply_parabolic_and_source_limits(
            jnp.inf, state, cases.GRID_SPACING, cases.GAMMA, config, params, registered_variables, C_cfl
        )
    )
    assert limit == expected(tables=True)
    assert expected(tables=False) != expected(tables=True)


# -------------------------------------------------------------
# ================= the FUV line-of-sight cache ================
# -------------------------------------------------------------


def _sharding(split=(2, 2, 1)):
    names = ("variable", "x", "y", "z")
    mesh = jax.make_mesh((1,) + split, names, axis_types=(AxisType.Auto,) * 4, devices=jax.devices()[:4])
    return NamedSharding(mesh, PartitionSpec(*names))


def _cache_box(cache, cooling_options=None, **options):
    """The finite-difference model-B box on a ghost-cell grid (open boundaries), a few adaptive steps."""
    return _box(
        "fd",
        NATIVE_JAX,
        boundary=OPEN_BOUNDARY,
        fixed_timestep=False,
        cooling_options=dict(cache_fuv_geometry=cache, **(cooling_options or {})),
        **options,
    )


def test_fuv_cache_filled_once_and_read_by_the_step(monkeypatch, fresh_traces):
    """``prepare_step_params`` fills the cache with the factor of the padded cell centres; a run with the cache
    equals the run without it, and the step reads the cache (a cache halved in ``prepare_step_params`` changes the
    run)."""
    state, config, params, registered_variables = _cache_box(cache=True)
    helper_data = _helper_data(config)
    padded_shape = (state.shape[0],) + tuple(n + 2 * config.num_ghost_cells for n in state.shape[1:])
    prepared = prepare_step_params(params, config, helper_data, registered_variables, padded_shape)
    cache = prepared.cooling_params.fuv_source_params.los_factor_cache
    assert cache.shape == padded_shape[1:]
    np.testing.assert_array_equal(
        np.asarray(cache),
        np.asarray(cooling.fuv_line_of_sight_factor(
            params.cooling_params.fuv_source_params,
            helper_data.cell_centers_x, helper_data.cell_centers_y, helper_data.cell_centers_z,
        )),
    )
    # nothing else is prepared
    assert prepare_step_params(
        params, _cache_box(cache=False)[1], helper_data, registered_variables, padded_shape
    ) is params

    params = params._replace(t_end=3 * ORDER_DT)
    with_cache = np.asarray(time_integration(state, config, params, registered_variables))
    _, uncached_config, _, _ = _cache_box(cache=False)
    without_cache = np.asarray(time_integration(state, uncached_config, params, registered_variables))
    assert _largest_relative_difference(with_cache, without_cache) <= COMPOSITION_TOLERANCE

    factor = _step_params.fuv_line_of_sight_factor
    monkeypatch.setattr(_step_params, "fuv_line_of_sight_factor", lambda *arguments: 0.5 * factor(*arguments))
    jax.clear_caches()
    halved = np.asarray(time_integration(state, config, params, registered_variables))
    assert _largest_relative_difference(halved, with_cache) > 1e-6


@pytest.mark.devices(4)
def test_fuv_cache_keeps_the_sharding():
    """On a 2 x 2 split the prepared cache is split like the state (not one whole field per device)."""
    state, config, params, registered_variables = _cache_box(cache=True)
    sharding = _sharding()
    helper_data = get_helper_data(config, sharding, padded=True, requirements=_helper_data_requirements(config))
    placed = _place_params_on_mesh(params, sharding, config)
    padded_shape = (state.shape[0],) + tuple(n + 2 * config.num_ghost_cells for n in state.shape[1:])
    with sharding.mesh, pallas_mesh_context(sharding.mesh, sharding.spec, config.backend_config.halo_exchange):
        prepared = jax.jit(
            lambda params, helper_data: prepare_step_params(params, config, helper_data, registered_variables,
                                                            padded_shape)
        )(placed, helper_data)
    cache = prepared.cooling_params.fuv_source_params.los_factor_cache
    spatial = NamedSharding(sharding.mesh, PartitionSpec(*sharding.spec[1:]))
    assert cache.sharding.is_equivalent_to(spatial, 3)
    local = tuple(n // 2 for n in padded_shape[1:3]) + padded_shape[3:]
    assert [shard.data.shape for shard in cache.addressable_shards] == [local] * 4


@pytest.mark.devices(4)
def test_fuv_cache_pinned_also_with_runtime_debugging(monkeypatch, fresh_traces):
    """The ``runtime_debugging`` (checkify) path enters the mesh contexts of the run too, so the cache is pinned to the
    sharding of the state there as well; the run equals the plain sharded run."""
    pins = []
    spatial_sharding = _step_params._spatial_sharding_of_the_state

    def recording(config):
        pins.append(spatial_sharding(config))
        return pins[-1]

    monkeypatch.setattr(_step_params, "_spatial_sharding_of_the_state", recording)
    state, config, params, registered_variables = _cache_box(cache=True)
    params = params._replace(t_end=2 * ORDER_DT)
    sharding = _sharding()
    plain = time_integration(jax.device_put(state, sharding), config, params, registered_variables, sharding=sharding)
    debugged = time_integration(
        jax.device_put(state, sharding), config._replace(runtime_debugging=True), params, registered_variables,
        sharding=sharding,
    )
    spatial = NamedSharding(sharding.mesh, PartitionSpec(*sharding.spec[1:]))
    assert len(pins) == 2
    assert all(pin is not None and pin.is_equivalent_to(spatial, 3) for pin in pins)
    assert _largest_relative_difference(np.asarray(debugged), np.asarray(plain)) <= COMPOSITION_TOLERANCE


@pytest.mark.devices(4)
def test_fuv_cache_sharded_run_equals_one_device():
    """Model B's operator-split cooling with the cached factor (and the cooling-time limit) on four devices equals
    the one-device run to rounding."""
    state, config, params, registered_variables = _cache_box(
        cache=True, cooling_options=dict(cooling_timestep_limit=True)
    )
    params = params._replace(t_end=3 * ORDER_DT)
    one = np.asarray(time_integration(jax.device_put(state, jax.devices()[0]), config, params, registered_variables))
    sharding = _sharding()
    four = time_integration(jax.device_put(state, sharding), config, params, registered_variables, sharding=sharding)
    assert four.sharding.is_equivalent_to(sharding, 4)
    assert np.all(np.isfinite(one))
    assert _largest_relative_difference(np.asarray(four), one) <= 1e-12
