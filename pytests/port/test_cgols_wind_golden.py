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
  and ``cluster_positions``;
* ``test_full_step_equals_fork``: full steps through ``time_integration`` with the wind on, in float64 (VL2 with the
  CGOLS finite-volume settings and FD LSRK4 without the positivity-preserving WENO; one fixed step, and adaptive
  steps with the onset limit). They pin the stage wiring: which state each stage evaluates the source at and over
  which stage time step (VL2: predictor ``dt / 2`` at ``W^n``, corrector ``dt`` at ``W^{n+1/2}``).

Precision of the comparisons. The golden file was written on the CPU of the development machine.

* Sources, hook, limit, mesh (float32): bit for bit when JAX's platform is the CPU (the port runs the fork's module
  unchanged, and the hook adds the source to zeros). On other hardware XLA rounds differently, so there each variable
  may differ by ``_SOURCE_ULPS`` float32 ulp of its largest magnitude: the source is a few elementwise operations on
  one reduction (the volume of a sphere). The momentum source ``m (sqrt(1 + drho / rho) - 1)`` cancels, so it also
  gets ``_MOMENTUM_ULPS`` ulp of the momentum of the cell, which it is added to.
* Cluster tables: exact everywhere (host NumPy; the device only stores the float32 values).
* Full steps (float64): to 1e-12 of each variable's largest magnitude on the CPU, not bit for bit: XLA:CPU splits
  its reductions over the threads it has, and with 8 instead of 32 cores the same runs differed by up to 4e-16 of
  each variable's largest magnitude (1.3e-13 relative in a cell). Elsewhere to 2e-14
  (``_STEP_TOLERANCE_OTHER``; one H200 differs by up to 4.8e-15). The stage-wiring errors these runs pin change the states by 4e-3 to 6e-1.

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
from _backend_rule import assert_bitwise_on_cpu, largest_per_variable, on_cpu  # noqa: E402
import make_golden_cgols_wind as evaluation  # noqa: E402

GOLDEN_PATH = os.path.join(_HERE, "golden", "cgols_wind.npz")

#: Off the CPU, in float32 eps, each about twice what one H200 gave on 2026-12-22 (``port/gpu_diag``): the largest
#: source of the variable (density 7.0, energy 6.2, comoving momenta 5.1; the cells at the edge of a sphere, whose
#: weight is a small difference of coordinates), the momentum of the cell itself for a momentum source (2.1, in one
#: cell of the disk where the source is 0.19 of the momentum; 1.1 elsewhere) and the time-step limit (2).
_SOURCE_ULPS = 16
_MOMENTUM_ULPS = 4
_LIMIT_ULPS = 4

#: Full steps (float64), the tolerance relative to each variable's largest magnitude: on the CPU (thread-count
#: rounding of the reductions) and elsewhere (4.8e-15 on one H200, 2026-12-22).
_STEP_TOLERANCE_CPU = 1e-12
_STEP_TOLERANCE_OTHER = 2e-14


def _assert_source_matches(value, reference, label):
    """
    A source equals its reference bit for bit on the CPU. Elsewhere within ``_SOURCE_ULPS`` float32 ulps of the
    variable's largest source and, for the momenta, ``_MOMENTUM_ULPS`` ulps of the momentum of the cell itself: the
    source is ``m (sqrt(1 + drho / rho) - 1)``. On the GPU the division and the square root are not correctly rounded
    (up to 2 and 1 ulp from the CPU on the same inputs); the subtraction of 1 is exact, so an ulp of the root, a
    number just above 1, is an error of ``eps |m|`` however small the source is. The stage adds the source to ``m``,
    where that is an ulp.
    """
    eps = float(np.finfo(np.float32).eps)
    allowed = _SOURCE_ULPS * eps * largest_per_variable(reference) * np.ones(reference.shape)
    momenta = slice(1, 4)
    allowed[momenta] += _MOMENTUM_ULPS * eps * np.abs(cases.conserved_state()[momenta])
    assert_bitwise_on_cpu(value, reference, allowed, label)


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
    _assert_source_matches(source, reference, f"source {name}@{time}")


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
    _assert_source_matches(increment, golden[f"source/{name}@{time}"], f"hook {name}@{time}")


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
    allowed = 0.0 if np.isinf(reference) else _LIMIT_ULPS * np.finfo(np.float32).eps * np.abs(reference)
    assert_bitwise_on_cpu(limit, reference, allowed, f"limit {name}@{time}")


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
    _assert_source_matches(source, golden[f"source/{name}@{time}"], f"{split} mesh {name}@{time}")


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


@pytest.mark.parametrize("name", sorted(cases.STEP_CASES))
def test_full_step_equals_fork(name, golden):
    """A full step (or a few adaptive steps) with the wind on equals the fork's final state (float64) to 1e-12 of
    each variable's largest magnitude on the CPU, 2e-14 elsewhere (see the module docstring)."""
    with jax.enable_x64(True):
        final = evaluation.run_step(name)
    reference = golden[f"step/{name}"]
    assert reference.dtype == np.float64 and final.shape == reference.shape
    tolerance = _STEP_TOLERANCE_CPU if on_cpu() else _STEP_TOLERANCE_OTHER
    scale = np.max(np.abs(reference), axis=(1, 2, 3), keepdims=True)
    difference = float(np.max(np.abs(final - reference) / scale))
    print(f"{name}: largest difference port vs fork {difference:.2e} of each variable's largest magnitude")
    assert difference <= tolerance
