"""
The hook points of the port in the time step (``port/PORT_SPEC.md``, decisions D2 and D3).

* ``params.step_start_time`` is the time at the start of the step inside the per-step updates (probed with a
  ``config.per_step_update`` callable, which gets the end-of-step time and dt), also in a step that the step retry
  repeats at half the step size.
* The static gates ``has_post_step_updates`` and ``has_source_time_step_limit`` are False for default
  configurations, so the time loop traces nothing new there.
* With a gate monkeypatched to True, ``post_step_updates`` runs after the evolve of every attempt of a step, at the
  middle of the step, and ``source_time_step_limit`` limits the time step with the start-of-step time (not with
  ``fixed_timestep``).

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
    FINITE_VOLUME,
    NATIVE_JAX,
    OPEN_BOUNDARY,
)
from astronomix.option_classes.simulation_config import VL2

# astronomix containers
from astronomix import (
    BackendConfig,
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
from astronomix._modules import _post_step_updates, _source_time_step_limits
# the module (the package re-exports the function under the same name)
time_integration_module = importlib.import_module("astronomix.time_stepping.time_integration")

pytestmark = pytest.mark.x64

NUM_CELLS = 128


def _state_checksum(state):
    """A scalar that changes with any cell of the state (to follow a state from one hook to the next)."""
    weights = 1.0 + jnp.arange(state.size, dtype=state.dtype).reshape(state.shape) / state.size
    return jnp.sum(weights * state**2)


def _run(per_step_update, C_cfl=0.4, step_retry=False, t_end=0.02, fixed_timestep=False, num_timesteps=10):
    """
    Run a 1D finite-difference problem on 128 cells with a per-step update callable.

    At C_cfl 0.4 the problem is a Sod shock tube; at a larger CFL number it is the double rarefaction u = -+3.7
    (positivity-preserving WENO), whose oversized steps the step retry repeats at half the step size.

    Returns:
        The final primitive state.
    """
    oversized = C_cfl > 1.0
    config = SimulationConfig(
        dimensionality=1,
        num_cells=NUM_CELLS,
        backend_config=BackendConfig(backend=NATIVE_JAX),
        boundary_settings=BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY),
        solver_config=FDSolverConfig(weno_positivity_preserving=oversized),
        positivity_config=PositivityConfig(step_retry=step_retry),
        per_step_update=per_step_update,
        fixed_timestep=fixed_timestep,
        num_timesteps=num_timesteps,
    )
    params = SimulationParams(t_end=t_end, gamma=1.4, C_cfl=C_cfl)
    registered_variables = get_registered_variables(config)
    x = (jnp.arange(NUM_CELLS) + 0.5) / NUM_CELLS
    if oversized:
        density = jnp.ones_like(x)
        velocity = jnp.where(x < 0.5, -3.7, 3.7)
        pressure = jnp.full_like(x, 0.4)
    else:
        density = jnp.where(x < 0.5, 1.0, 0.125)
        velocity = jnp.zeros_like(x)
        pressure = jnp.where(x < 0.5, 1.0, 0.1)
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=density,
        velocity_x=velocity,
        gas_pressure=pressure,
    )
    config = finalize_config(config, state.shape)
    return np.asarray(time_integration(state, config, params, registered_variables))


def _start_time_probe(records):
    """A ``config.per_step_update`` that records (step_start_time, dt, current_time, checksum of its input state,
    whether ``step_start_time + dt == current_time`` in the traced precision) and leaves the state unchanged.

    The exact relation is evaluated inside the trace: the values that reach the host can be rounded to float32
    (seen with ``jax.enable_x64`` as a context manager, as the test configuration uses it, on upstream as well), so
    on the host only the same value compares exactly with itself.
    """

    def record(step_start_time, dt, current_time, checksum, end_is_start_plus_dt):
        records.append(
            (float(step_start_time), float(dt), float(current_time), float(checksum), bool(end_is_start_plus_dt))
        )

    def per_step_update(primitive_state, dt, current_time, config, params, helper_data, registered_variables):
        jax.debug.callback(
            record,
            params.step_start_time,
            dt,
            current_time,
            _state_checksum(primitive_state),
            params.step_start_time + dt == current_time,
            ordered=True,
        )
        return primitive_state

    return per_step_update


def _assert_start_times(records, t_end):
    """Every attempt's start time plus its dt is its end time; each step starts where the previous accepted one
    ended (a retried attempt starts where the attempt it repeats started, at half its dt)."""
    assert records[0][0] == 0.0
    num_retries = 0
    for (start, dt, end, _, _), (next_start, next_dt, _, _, _) in zip(records, records[1:]):
        if next_start == start:
            # a retry of the same step at half the step size
            num_retries += 1
            assert next_dt == pytest.approx(0.5 * dt, rel=1e-6)
        else:
            assert next_start == pytest.approx(end, rel=1e-6)
    for _, _, _, _, end_is_start_plus_dt in records:
        assert end_is_start_plus_dt
    assert records[-1][2] == pytest.approx(t_end, rel=1e-6)
    return num_retries


def test_step_start_time_is_the_loop_time():
    """``params.step_start_time`` is the start of the step in every per-step update of an adaptive run."""
    records = []
    _run(_start_time_probe(records))
    assert len(records) >= 4
    assert _assert_start_times(records, 0.02) == 0


def test_step_start_time_kept_in_a_retried_step():
    """A step that the retry repeats at half the step size keeps its start time."""
    records = []
    final = _run(_start_time_probe(records), C_cfl=2.5, step_retry=True)
    assert np.all(np.isfinite(final))
    assert _assert_start_times(records, 0.02) >= 1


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
    """Until the physics tasks fill them in, the hooks change nothing."""
    state = jnp.arange(6.0).reshape(3, 2)
    config = SimulationConfig()
    params = SimulationParams()
    registered_variables = get_registered_variables(config)
    unchanged = _post_step_updates.post_step_updates(state, 0.1, config, params, None, registered_variables, 0.05)
    assert unchanged is state
    limit = _source_time_step_limits.source_time_step_limit(state, 0.0, config, params, None, registered_variables)
    assert limit == jnp.inf


def test_post_step_updates_after_the_evolve_at_mid_step(monkeypatch):
    """With the gate on, ``post_step_updates`` gets the evolved state of every attempt with its dt and the time at
    the middle of the step, and its result is the state the next step starts from."""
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
        jax.debug.callback(
            record,
            dt,
            mid_step_time,
            params.step_start_time,
            _state_checksum(primitive_state),
            _state_checksum(updated_state),
            mid_step_time == params.step_start_time + 0.5 * dt,
            ordered=True,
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
            start, dt, _, checksum_before, _ = pre_record
            post_dt, mid_step_time, post_start, checksum_in, _, is_mid_step = post_record
            assert post_dt == dt
            assert post_start == start
            assert is_mid_step
            assert mid_step_time == pytest.approx(start + 0.5 * dt, rel=1e-6)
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
    """With the gate on, the limit caps the adaptive step and is evaluated with the start-of-step time; with a fixed
    time step it is not evaluated."""
    limit_records = []
    limit = 1.0e-3

    def record(time):
        limit_records.append(float(time))

    def recording_limit(primitive_state, time, config, params, helper_data, registered_variables):
        jax.debug.callback(record, time, ordered=True)
        return jnp.asarray(limit, primitive_state.dtype)

    monkeypatch.setattr(time_integration_module, "has_source_time_step_limit", lambda config: True)
    monkeypatch.setattr(time_integration_module, "source_time_step_limit", recording_limit)

    pre_records = []
    _run(_start_time_probe(pre_records), t_end=0.0045)
    assert [record[0] for record in pre_records] == limit_records
    dts = [record[1] for record in pre_records]
    assert len(dts) == 5
    assert dts[:-1] == pytest.approx([limit] * 4, rel=1e-6)
    assert dts[-1] == pytest.approx(0.0005, rel=1e-5)

    limit_records.clear()
    pre_records = []
    _run(_start_time_probe(pre_records), t_end=0.01, fixed_timestep=True, num_timesteps=4)
    assert limit_records == []
    assert [record[1] for record in pre_records] == pytest.approx([0.0025] * 4, rel=1e-6)
