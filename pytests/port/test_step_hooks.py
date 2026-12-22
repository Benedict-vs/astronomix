"""
The hook points of the port in the time step (``port/PORT_SPEC.md``, decisions D2 and D3).

* ``params.step_start_time`` is the time at the start of the step everywhere inside the step: in the time-step
  estimator, in the per-step updates (probed with a ``config.per_step_update`` callable, which gets the end-of-step
  time and dt) and in the evolve, also in a step that the step retry repeats at half the step size.
* The static gates ``has_post_step_updates`` and ``has_source_time_step_limit`` are False for default
  configurations, so the time loop traces nothing new there.
* With a gate monkeypatched to True, ``post_step_updates`` runs after the evolve of every attempt of a step, at the
  middle of the step, and ``source_time_step_limit`` limits the time step with the start-of-step time (not with
  ``fixed_timestep``); both see the start-of-step time in ``params.step_start_time``.
* The step (estimator, per-step updates, evolve) runs with the parameters ``prepare_step_params`` returns, the
  snapshot diagnostics with the original ones.
* ``LoopState.chemistry_clock`` passes through ``_integrate_core`` unchanged in every loop backend.

The probes send their values to the host with :func:`_exact_callback`, which transports every float as the bits of
its float64 value. A plain ``jax.debug.callback`` hands its operands to ``jax.device_put`` in the thread that runs
the callback, and the test configuration enables 64-bit floats with ``jax.enable_x64``, a context manager whose
setting is local to the thread that enters it: a callback that XLA:CPU runs on one of its worker threads (where
64-bit floats are off) receives its float64 operands rounded to float32, one that it runs on the calling thread
receives them unchanged. Which thread runs which callback depends on the scheduling, so two probes of the same
traced value could report different host values.

    JAX_PLATFORMS=cpu python -m pytest pytests/port/test_step_hooks.py
"""

# general
import importlib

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
    FINITE_VOLUME,
    NATIVE_JAX,
    OPEN_BOUNDARY,
)
from astronomix.option_classes.simulation_config import VL2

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
    SnapshotSettings,
)

# astronomix functions
from astronomix import (
    construct_primitive_state,
    finalize_config,
    get_registered_variables,
    time_integration,
)
from astronomix._modules import _post_step_updates, _source_time_step_limits

# the module (the package re-exports the function under the same name)
time_integration_module = importlib.import_module("astronomix.time_stepping.time_integration")

pytestmark = pytest.mark.x64

NUM_CELLS = 128


def _exact_callback(record, *values):
    """
    ``jax.debug.callback(record, *values, ordered=True)`` with the float values transported as the bits of their
    float64 value (two uint32), so that the host gets them unrounded whatever the 64-bit setting of the thread that
    runs the callback (see the module docstring). ``record`` receives Python floats and bools.

    Args:
        record: The host function.
        values: Scalars: floats (traced or not) and booleans.
    """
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


def _state_checksum(state):
    """A scalar that changes with any cell of the state (to follow a state from one hook to the next)."""
    weights = 1.0 + jnp.arange(state.size, dtype=state.dtype).reshape(state.shape) / state.size
    return jnp.sum(weights * state**2)


def _build(per_step_update=None, solver="fd", C_cfl=0.4, step_retry=False, t_start=0.0, t_end=0.02, **options):
    """
    Build a small problem: 1D finite differences on 128 cells, or a 3D VL2 blast on 12^3 cells (``solver="vl2"``).

    In 1D at C_cfl 0.4 the problem is a Sod shock tube; at a larger CFL number it is the double rarefaction
    u = -+3.7 (positivity-preserving WENO), whose oversized steps the step retry repeats at half the step size.

    Returns:
        The primitive state, the finalized configuration, the parameters and the registered variables.
    """
    if solver == "fd":
        oversized = C_cfl > 1.0
        config = SimulationConfig(
            dimensionality=1,
            num_cells=NUM_CELLS,
            backend_config=BackendConfig(backend=NATIVE_JAX),
            boundary_settings=BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY),
            solver_config=FDSolverConfig(weno_positivity_preserving=oversized),
            positivity_config=PositivityConfig(step_retry=step_retry),
            per_step_update=per_step_update,
            **options,
        )
        gamma = 1.4
        registered_variables = get_registered_variables(config)
        x = (jnp.arange(NUM_CELLS) + 0.5) / NUM_CELLS
        if oversized:
            fields = dict(
                density=jnp.ones_like(x),
                velocity_x=jnp.where(x < 0.5, -3.7, 3.7),
                gas_pressure=jnp.full_like(x, 0.4),
            )
        else:
            fields = dict(
                density=jnp.where(x < 0.5, 1.0, 0.125),
                velocity_x=jnp.zeros_like(x),
                gas_pressure=jnp.where(x < 0.5, 1.0, 0.1),
            )
    else:
        num_cells = 12
        open_axis = BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY)
        config = SimulationConfig(
            dimensionality=3,
            num_cells=num_cells,
            solver_mode=FINITE_VOLUME,
            solver_config=FVSolverConfig(time_integrator=VL2),
            backend_config=BackendConfig(backend=NATIVE_JAX),
            boundary_settings=BoundarySettings(open_axis, open_axis, open_axis),
            positivity_config=PositivityConfig(step_retry=step_retry),
            per_step_update=per_step_update,
            **options,
        )
        gamma = 5.0 / 3.0
        registered_variables = get_registered_variables(config)
        centres = (jnp.arange(num_cells) + 0.5) / num_cells - 0.5
        x, y, z = jnp.meshgrid(centres, centres, centres, indexing="ij")
        radius = jnp.sqrt(x**2 + y**2 + z**2)
        fields = dict(
            density=1.0 + 0.2 * jnp.exp(-(radius / 0.2) ** 2),
            velocity_x=0.1 * jnp.sin(2.0 * jnp.pi * y),
            velocity_y=jnp.zeros_like(x),
            velocity_z=jnp.zeros_like(x),
            gas_pressure=jnp.where(radius < 0.2, 10.0, 0.1),
        )
    params = SimulationParams(t_start=t_start, t_end=t_end, gamma=gamma, C_cfl=C_cfl)
    state = construct_primitive_state(config=config, registered_variables=registered_variables, **fields)
    config = finalize_config(config, state.shape)
    return state, config, params, registered_variables


def _run(per_step_update, **options):
    """Run :func:`_build`'s problem with ``time_integration`` and return the final state."""
    state, config, params, registered_variables = _build(per_step_update, **options)
    final = np.asarray(time_integration(state, config, params, registered_variables))
    jax.effects_barrier()
    return final


def _start_time_probe(records):
    """A ``config.per_step_update`` that records (step_start_time, dt, current_time, checksum of its input state,
    whether ``step_start_time + dt == current_time`` in the traced precision, ``params.dt_max``) and leaves the state
    unchanged."""

    def record(step_start_time, dt, current_time, checksum, end_is_start_plus_dt, dt_max):
        records.append(
            (
                float(step_start_time),
                float(dt),
                float(current_time),
                float(checksum),
                bool(end_is_start_plus_dt),
                float(dt_max),
            )
        )

    def per_step_update(primitive_state, dt, current_time, config, params, helper_data, registered_variables):
        _exact_callback(
            record,
            params.step_start_time,
            dt,
            current_time,
            _state_checksum(primitive_state),
            params.step_start_time + dt == current_time,
            params.dt_max,
        )
        return primitive_state

    return per_step_update


def _assert_start_times(records, t_start, t_end):
    """Every attempt's start time plus its dt is its end time; each step starts where the previous accepted one
    ended (a retried attempt starts where the attempt it repeats started, at half its dt). Returns the number of
    retried attempts."""
    assert records
    assert records[0][0] == pytest.approx(t_start, rel=1e-12, abs=0.0)
    num_retries = 0
    for record, next_record in zip(records, records[1:]):
        if next_record[0] == record[0]:
            # a retry of the same step at half the step size
            num_retries += 1
            assert next_record[1] == pytest.approx(0.5 * record[1], rel=1e-12)
        else:
            assert next_record[0] == pytest.approx(record[2], rel=1e-12)
    for record in records:
        assert record[4]
    assert records[-1][2] == pytest.approx(t_end, rel=1e-12)
    return num_retries


@pytest.fixture
def evolve_records(monkeypatch):
    """Wrap both evolves in the time-integration module; each call records (step_start_time, dt, dt_max)."""
    records = []

    def record(step_start_time, dt, dt_max):
        records.append((float(step_start_time), float(dt), float(dt_max)))

    def wrap(evolve):
        def recording_evolve(state, dt, gamma, config, params, *rest):
            _exact_callback(record, params.step_start_time, dt, params.dt_max)
            return evolve(state, dt, gamma, config, params, *rest)

        return recording_evolve

    monkeypatch.setattr(time_integration_module, "_evolve_state_fd", wrap(time_integration_module._evolve_state_fd))
    monkeypatch.setattr(time_integration_module, "_evolve_state_fv", wrap(time_integration_module._evolve_state_fv))
    return records


@pytest.fixture
def estimator_records(monkeypatch):
    """Wrap the finite-difference hydro estimator; each call records params.step_start_time."""
    records = []
    estimator = time_integration_module._cfl_time_step_fd_hydro

    def recording_estimator(primitive_state, grid_spacing, dt_max, gamma, config, params, *rest):
        _exact_callback(records.append, params.step_start_time)
        return estimator(primitive_state, grid_spacing, dt_max, gamma, config, params, *rest)

    monkeypatch.setattr(time_integration_module, "_cfl_time_step_fd_hydro", recording_estimator)
    return records


@pytest.mark.parametrize(
    "case",
    [
        dict(),
        dict(t_start=0.3, t_end=0.32),
        dict(C_cfl=2.5, step_retry=True),
        dict(fixed_timestep=True, num_timesteps=8),
    ],
    ids=["adaptive", "t_start", "step_retry", "fixed_step"],
)
def test_step_start_time_is_the_loop_time(case, evolve_records, estimator_records):
    """``params.step_start_time`` is the start of the step in the estimator, in every per-step update and in every
    evolve, also in the attempts of a retried step."""
    records = []
    final = _run(_start_time_probe(records), **case)
    assert np.all(np.isfinite(final))
    num_retries = _assert_start_times(records, case.get("t_start", 0.0), case.get("t_end", 0.02))
    if case.get("step_retry"):
        assert num_retries >= 1
    else:
        assert num_retries == 0
    # the evolve of every attempt sees the same start time and dt as the per-step update before it
    assert [(start, dt) for start, dt, _ in evolve_records] == [(record[0], record[1]) for record in records]
    # the estimator (once per step, not per attempt) sees the start of each step
    if case.get("fixed_timestep"):
        assert estimator_records == []
    else:
        assert estimator_records == list(dict.fromkeys(record[0] for record in records))


def test_step_start_time_in_the_vl2_evolve(evolve_records):
    """The finite-volume (VL2) evolve sees the start of the step too."""
    records = []
    _run(_start_time_probe(records), solver="vl2")
    assert _assert_start_times(records, 0.0, 0.02) == 0
    assert [(start, dt) for start, dt, _ in evolve_records] == [(record[0], record[1]) for record in records]


@pytest.mark.parametrize(
    "solver",
    ["fd", "fd_mhd", "vl2"],
)
def test_gates_false_for_default_configs(solver):
    """Neither the post-step updates nor a source time-step limit are active in a default configuration."""
    if solver == "fd":
        config = SimulationConfig(dimensionality=1, num_cells=16)
        shape = (3, 16)
    elif solver == "fd_mhd":
        config = SimulationConfig(dimensionality=2, num_cells=16, mhd=True)
        shape = (get_registered_variables(config).num_vars, 16, 16)
    else:
        config = SimulationConfig(
            dimensionality=3, num_cells=8, solver_mode=FINITE_VOLUME, solver_config=FVSolverConfig(time_integrator=VL2)
        )
        shape = (5, 8, 8, 8)
    for candidate in (config, finalize_config(config, shape)):
        assert _post_step_updates.has_post_step_updates(candidate) is False
        assert _source_time_step_limits.has_source_time_step_limit(candidate) is False


def test_skeleton_bodies_are_identities():
    """In a default configuration (no update, no limit active) the hooks change nothing."""
    state = jnp.arange(6.0).reshape(3, 2)
    config = SimulationConfig()
    params = SimulationParams()
    registered_variables = get_registered_variables(config)
    unchanged = _post_step_updates.post_step_updates(state, 0.1, config, params, None, registered_variables, 0.05)
    assert unchanged is state
    limit = _source_time_step_limits.source_time_step_limit(state, 0.0, config, params, None, registered_variables)
    assert limit == jnp.inf


def test_post_step_updates_after_the_evolve_at_mid_step(monkeypatch):
    """With the gate on, ``post_step_updates`` gets the evolved state of every attempt with its dt, the time at the
    middle of the step and the start of the step in ``params.step_start_time``, and its result is the state the next
    step starts from."""
    post_records = []

    def record(dt, mid_step_time, step_start_time, checksum_in, checksum_out, is_mid_step):
        post_records.append(
            (
                float(dt),
                float(mid_step_time),
                float(step_start_time),
                float(checksum_in),
                float(checksum_out),
                bool(is_mid_step),
            )
        )

    def recording_post_step_updates(
        primitive_state, dt, config, params, helper_data, registered_variables, mid_step_time
    ):
        # A visible change, to see that the result is what the next step starts from.
        updated_state = primitive_state.at[registered_variables.pressure_index].multiply(1.0 + 1e-3)
        _exact_callback(
            record,
            dt,
            mid_step_time,
            params.step_start_time,
            _state_checksum(primitive_state),
            _state_checksum(updated_state),
            mid_step_time == params.step_start_time + 0.5 * dt,
        )
        return updated_state

    monkeypatch.setattr(time_integration_module, "has_post_step_updates", lambda config: True)
    monkeypatch.setattr(time_integration_module, "post_step_updates", recording_post_step_updates)

    for C_cfl, step_retry in ((0.4, False), (2.5, True)):
        pre_records = []
        post_records.clear()
        _run(_start_time_probe(pre_records), C_cfl=C_cfl, step_retry=step_retry)
        # one post-step update per attempt, with the attempt's dt, at its mid-step time
        assert len(post_records) == len(pre_records)
        for pre_record, post_record in zip(pre_records, post_records):
            start, dt, _, checksum_before, _, _ = pre_record
            post_dt, mid_step_time, post_start, checksum_in, _, is_mid_step = post_record
            assert post_dt == dt
            assert post_start == start
            assert is_mid_step
            assert mid_step_time == pytest.approx(start + 0.5 * dt, rel=1e-12)
            # it sees the evolved state, not the one the step started from
            assert checksum_in != checksum_before
        # an accepted attempt's result (pressure raised by 1e-3) is what the next step starts from
        accepted = [
            index for index in range(len(pre_records) - 1) if pre_records[index + 1][0] != pre_records[index][0]
        ]
        assert accepted
        for index in accepted:
            assert pre_records[index + 1][3] == post_records[index][4]
            assert post_records[index][4] != post_records[index][3]
        if step_retry:
            assert len(accepted) < len(pre_records) - 1


def test_source_time_step_limit_applied_with_the_start_time(monkeypatch):
    """With the gate on, the limit caps the adaptive step and is evaluated with the start-of-step time, as its
    argument and in ``params.step_start_time``; with a fixed time step it is not evaluated."""
    limit_records = []
    limit = 1.0e-3

    def record(time, time_in_params):
        limit_records.append((float(time), bool(time_in_params)))

    def recording_limit(primitive_state, time, config, params, helper_data, registered_variables):
        _exact_callback(record, time, params.step_start_time == time)
        return jnp.asarray(limit, primitive_state.dtype)

    monkeypatch.setattr(time_integration_module, "has_source_time_step_limit", lambda config: True)
    monkeypatch.setattr(time_integration_module, "source_time_step_limit", recording_limit)

    pre_records = []
    _run(_start_time_probe(pre_records), t_end=0.0045)
    assert [record[0] for record in pre_records] == [time for time, _ in limit_records]
    assert all(time_in_params for _, time_in_params in limit_records)
    dts = [record[1] for record in pre_records]
    assert len(dts) == 5
    assert dts[:-1] == pytest.approx([limit] * 4, rel=1e-12)
    assert dts[-1] == pytest.approx(0.0005, rel=1e-12)

    limit_records.clear()
    pre_records = []
    _run(_start_time_probe(pre_records), t_end=0.01, fixed_timestep=True, num_timesteps=4)
    assert limit_records == []
    assert [record[1] for record in pre_records] == pytest.approx([0.0025] * 4, rel=1e-12)


def test_the_step_runs_with_the_prepared_params(monkeypatch, evolve_records):
    """``prepare_step_params`` gets the padded state shape; the estimator, the per-step updates and the evolve run
    with the parameters it returns, the snapshot diagnostics with the original ones."""
    marker = 12345.0  # a dt_max no other code sets; large, so that the estimator's clamp to it does nothing
    traced = {"prepare_calls": [], "estimator_dt_max": [], "snapshot_params": []}
    prepare_step_params = time_integration_module.prepare_step_params
    estimator = time_integration_module._cfl_time_step_fd_hydro
    record_snapshot = time_integration_module.record_snapshot

    def marking_prepare(params, config, helper_data, registered_variables, state_shape):
        traced["prepare_calls"].append(state_shape)
        traced["original_params"] = params
        prepared = prepare_step_params(params, config, helper_data, registered_variables, state_shape)
        traced["marked_dt_max"] = jnp.asarray(marker)
        return prepared._replace(dt_max=traced["marked_dt_max"])

    def tracing_estimator(primitive_state, grid_spacing, dt_max, gamma, config, params, *rest):
        traced["estimator_dt_max"].append(dt_max)
        return estimator(primitive_state, grid_spacing, dt_max, gamma, config, params, *rest)

    def tracing_record_snapshot(store, idx, time, state, helper_data, params, config, registered_variables):
        traced["snapshot_params"].append(params)
        return record_snapshot(store, idx, time, state, helper_data, params, config, registered_variables)

    monkeypatch.setattr(time_integration_module, "prepare_step_params", marking_prepare)
    monkeypatch.setattr(time_integration_module, "_cfl_time_step_fd_hydro", tracing_estimator)
    monkeypatch.setattr(time_integration_module, "record_snapshot", tracing_record_snapshot)

    pre_records = []
    state, config, params, registered_variables = _build(
        _start_time_probe(pre_records),
        return_snapshots=True,
        num_snapshots=2,
        snapshot_settings=SnapshotSettings(return_states=True),
    )
    params = params._replace(dt_max=1.0)
    snapshots = time_integration(state, config, params, registered_variables)
    jax.effects_barrier()

    assert traced["prepare_calls"] == [(3, NUM_CELLS + 2 * config.num_ghost_cells)]
    # the step: estimator (at trace time), per-step updates and evolves (at run time) see the marked dt_max
    assert traced["estimator_dt_max"]
    assert all(dt_max is traced["marked_dt_max"] for dt_max in traced["estimator_dt_max"])
    assert pre_records and all(record[5] == marker for record in pre_records)
    assert evolve_records and all(dt_max == marker for _, _, dt_max in evolve_records)
    # the snapshot recorder keeps the original params (with the snapshot clamp of dt_max)
    assert traced["snapshot_params"]
    for snapshot_params in traced["snapshot_params"]:
        assert snapshot_params is traced["original_params"]
        assert snapshot_params.dt_max is not traced["marked_dt_max"]
    assert np.all(np.isfinite(np.asarray(snapshots.states)))


@pytest.mark.parametrize(
    "case",
    [
        dict(),
        dict(C_cfl=2.5, step_retry=True),
        dict(fixed_timestep=True, num_timesteps=4),
        dict(differentiation_mode=BACKWARDS, num_checkpoints=4),
    ],
    ids=["adaptive_while", "step_retry", "fixed_step", "checkpointed"],
)
def test_chemistry_clock_passes_through_the_loop(case):
    """``_integrate_core`` starts every call with the clock of its configuration (task M3): without the chemistry
    sub-cycling a clock handed in is dropped and the loop carries none. (The clock of a run with sub-cycling, in
    every loop backend: ``test_chemistry_port.py::test_clock_in_every_loop_backend``.)"""
    state, config, params, registered_variables = _build(t_end=0.005, **case)
    padded_state = time_integration_module._prepare_padded_state(
        time_integration_module._seed_internal_energy(state, params, registered_variables),
        config,
        params,
        registered_variables,
    )
    loop_state = time_integration_module.LoopState(padded_state, None, jnp.asarray(0.25))

    @jax.jit
    def run(loop_state, params):
        return time_integration_module._integrate_core(
            config, params, registered_variables, None, None, loop_state, state.shape
        )

    _, final_loop_state, _, num_iterations = run(loop_state, params)
    assert int(num_iterations) > 0
    assert final_loop_state.chemistry_clock is None
    assert np.all(np.isfinite(np.asarray(final_loop_state.primitive_state)))
