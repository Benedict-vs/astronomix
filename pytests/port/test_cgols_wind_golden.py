"""
The CGOLS wind of the port equals the fork's (``port/PORT_SPEC.md`` D5, task M1), bit for bit, in float32.

``make_golden_cgols_wind.py`` evaluated the fork's wind on the fixed inputs of ``_cgols_wind_cases.py`` (central
sphere; clusters with the full-grid and the local-box kernel, summed and united spheres, the three momentum
conventions including the comoving ejecta; the smooth disk, at rest and comoving; four times of the schedule) and
checked there that the fork's finite-difference stage hook and the local-box kernel on two four-device meshes give
the same arrays. Here the port evaluates the same inputs through the same functions:

* ``test_source_equals_fork``: ``_cgols_wind_source``;
* ``test_explicit_sources_equals_fork``: the port's hook, ``explicit_sources`` with the time in
  ``params.step_start_time`` (only the wind on), which every scheme's stages call;
* ``test_time_step_limit_equals_fork``: ``source_time_step_limit`` (the wind's onset limit);
* ``test_local_box_on_a_mesh_equals_fork``: the local-box kernel inside the Pallas mesh context of four devices
  (its ``shard_map``);
* ``test_cluster_tables_equal_fork``: the host-side draws (``draw_cluster_schedule``, ``cholla_cluster_schedule``)
  and ``cluster_positions``.

All comparisons are exact: the port runs the fork's module unchanged, and the hook adds the source to zeros.

    JAX_PLATFORMS=cpu python -m pytest pytests/port/test_cgols_wind_golden.py
"""

# general
import os
import sys

# testing
import pytest

# jax
import jax
import jax.numpy as jnp

# numerics
import numpy as np

# astronomix containers
from astronomix import SimulationParams

# astronomix functions
from astronomix._modules._explicit_sources import explicit_sources, has_explicit_sources
from astronomix._modules._source_time_step_limits import has_source_time_step_limit, source_time_step_limit
from astronomix._pallas_helpers import pallas_mesh_context

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _cgols_wind_cases as cases  # noqa: E402
import make_golden_cgols_wind as evaluation  # noqa: E402

GOLDEN_PATH = os.path.join(_HERE, "golden", "cgols_wind.npz")

_CASE_TIMES = [(name, time) for name in cases.CASES for time in cases.TIMES]
_LOCAL_BOX_CASES = [name for name, case in cases.CASES.items() if case[3] == cases.KERNEL_LOCAL_BOX]


@pytest.fixture(scope="module")
def golden():
    with np.load(GOLDEN_PATH) as data:
        return {key: data[key] for key in data.files}


def _step_params(time):
    """The parameters of a step that starts at ``time``."""
    return SimulationParams(
        gamma=cases.GAMMA,
        C_cfl=cases.C_CFL,
        cgols_wind_params=evaluation.wind_params(),
        step_start_time=jnp.asarray(time),
    )


def test_golden_is_float32_and_from_a_fork_commit(golden):
    """The stored results are float32 (the precision of the runs) and name the fork's commit."""
    assert len(str(golden["fork_commit"])) == 40
    assert golden["source/central@0.05"].dtype == np.float32
    assert not jax.config.jax_enable_x64


@pytest.mark.parametrize("name,time", _CASE_TIMES)
def test_source_equals_fork(name, time, golden):
    """``_cgols_wind_source`` of the port equals the fork's bit for bit."""
    source = evaluation.evaluate_source(name, time)
    reference = golden[f"source/{name}@{time}"]
    if time > 0.0:
        assert np.any(reference != 0.0)
    np.testing.assert_array_equal(source, reference)


@pytest.mark.parametrize("name,time", _CASE_TIMES)
def test_explicit_sources_equals_fork(name, time, golden):
    """The hook of the stages, ``explicit_sources``, adds the wind at ``params.step_start_time``: the increment
    equals the fork's source (and its stage hook) bit for bit."""
    config = evaluation.wind_config(name)
    assert has_explicit_sources(config)
    increment = explicit_sources(
        jnp.asarray(cases.conserved_state()),
        jnp.asarray(cases.DT),
        cases.GAMMA,
        config,
        _step_params(time),
        evaluation.helper_data(),
        evaluation.registered_variables(config),
    )
    np.testing.assert_array_equal(np.asarray(increment), golden[f"source/{name}@{time}"])


@pytest.mark.parametrize("name,time", _CASE_TIMES)
def test_time_step_limit_equals_fork(name, time, golden):
    """``source_time_step_limit`` with the wind's limit on equals the fork's ``cgols_wind_time_step_limit``
    (``inf`` before the onset)."""
    config = evaluation.wind_config(name)
    assert has_source_time_step_limit(config)
    limit = source_time_step_limit(
        jnp.asarray(cases.primitive_state()),
        jnp.asarray(time),
        config,
        _step_params(time),
        evaluation.helper_data(),
        evaluation.registered_variables(config),
    )
    reference = golden[f"limit/{name}@{time}"]
    assert np.isinf(reference) == (time == 0.0)
    np.testing.assert_array_equal(np.asarray(limit), reference)


def test_gates_follow_the_switches():
    """The wind adds a source only when switched on, and limits the time step only with ``timestep_limit``."""
    config = evaluation.wind_config("central")
    off = config._replace(cgols_wind_config=config.cgols_wind_config._replace(cgols_wind=False))
    without_limit = config._replace(cgols_wind_config=config.cgols_wind_config._replace(timestep_limit=False))
    assert has_explicit_sources(config) and not has_explicit_sources(off)
    assert has_source_time_step_limit(config)
    assert not has_source_time_step_limit(without_limit) and not has_source_time_step_limit(off)


@pytest.mark.devices(4)
@pytest.mark.parametrize("split", sorted(cases.MESH_SPLITS))
@pytest.mark.parametrize("name", _LOCAL_BOX_CASES)
def test_local_box_on_a_mesh_equals_fork(name, split, golden):
    """On a mesh of four devices the local-box kernel builds each device's block in its ``shard_map``; the source
    equals the fork's one-device source bit for bit (the fork's mesh result is the same, see the generator)."""
    time = 0.5
    source = evaluation.evaluate_source_on_mesh(name, time, split, pallas_mesh_context)
    np.testing.assert_array_equal(source, golden[f"source/{name}@{time}"])


def test_local_box_on_a_mesh_runs_its_shard_map(monkeypatch):
    """The mesh path of the local-box kernel goes through ``shard_map`` (and the one-device path does not)."""
    import astronomix._modules._cgols_wind._cgols_wind as wind_module

    calls = []
    original = wind_module.shard_map

    def counting_shard_map(*args, **kwargs):
        calls.append(kwargs.get("mesh"))
        return original(*args, **kwargs)

    monkeypatch.setattr(wind_module, "shard_map", counting_shard_map)
    jax.clear_caches()
    evaluation.evaluate_source("local_scale", 0.15)
    assert not calls
    if len(jax.devices()) >= 4:
        evaluation.evaluate_source_on_mesh("local_scale", 0.15, "xy", pallas_mesh_context)
        assert len(calls) == 1 and calls[0].size == 4
    jax.clear_caches()


def test_cluster_tables_equal_fork(golden):
    """The host-side cluster draws and the living clusters at the case times equal the fork's (float64, exact)."""
    tables = evaluation.placement_tables()
    stored = {key for key in golden if key.startswith("placement/")}
    assert set(tables) == stored
    for key, value in tables.items():
        np.testing.assert_array_equal(value, golden[key], err_msg=key)
