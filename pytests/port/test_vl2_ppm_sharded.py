"""
The PPM corrector of the VL2 scheme (fork feature F12, ``port/PORT_SPEC.md`` task FV3) in the fused Pallas stage on a
device mesh: four CPU devices, Pallas interpret mode, float64, the problem and the helpers of
``test_vl2_sharded_ghost_cells.py`` (task FV2) with ``reconstruction=PIECEWISE_PARABOLIC``.

* ``test_sharded_run_equals_one_device``: splits (1, 2, 2, 1) and (1, 4, 1, 1), ghost cells with the shard layout,
  open and diode boundaries, with the first-order flux correction, one fixed step and a few CFL steps. The ghost layer
  is the smallest one of at least three whose padded extent splits (as ``CGOLS_FV_GHOST_CELLS=auto`` of ``cgols.py``
  picks it): on 12 x 12 x 16 cells three layers for the 2 x 2 split (shards of 9 cells, which the wrapper extends) and
  four for the four-way split (5 cells; a four-way split of the bare grid and of the padded one needs an even number
  of layers); on 8 x 8 x 16 cells four layers (shards of 8 and 4 cells, which the block tiles). The corrector runs the
  PPM kernel on the shards with their layout (not the native stages) and exchanges a halo of three cells; the final
  state equals the one-device run to rounding. The same on the periodic-roll layout (a periodic box of 16 x 16 x 8
  cells).
* ``test_shards_thinner_than_the_stencil_run_natively``: shards of two cells cannot serve the halo of three cells, so
  the stages run natively, with a warning, on both layouts; the result equals one device, and PLM (a halo of two)
  keeps the kernel. The ghost-cell case needs eight devices (see ``test_vl2_sharded_ghost_cells.py``).

    JAX_PLATFORMS=cpu python -m pytest -m "" pytests/port/test_vl2_ppm_sharded.py
"""

# general
import os
import sys

import warnings

# testing
import pytest

# jax
import jax

# numerics
import numpy as np

# astronomix constants
from astronomix import (
    PERIODIC_BOUNDARY,
    PIECEWISE_LINEAR,
    PIECEWISE_PARABOLIC,
    VL2,
)
from astronomix.option_classes.simulation_config import (
    GHOST_CELLS,
    PERIODIC_ROLL,
)

# astronomix containers
from astronomix import BoundarySettings1D

# astronomix functions
import astronomix._finite_volume._integrators as fv_integrators
import astronomix._finite_volume._stage_pallas as stage_pallas

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# The problem, the runs and the fixtures of the PLM tests of F15.
from test_vl2_sharded_ghost_cells import (  # noqa: E402
    _DIODE,
    _OPEN,
    ROUNDING,
    SPLITS,
    _problem,
    _relative_difference,
    _run,
    _sharding,
    without_shardy,  # noqa: F401 (a fixture)
)

pytestmark = [pytest.mark.x64, pytest.mark.devices(4)]

_PERIODIC = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)

#: A grid whose shards the wrapper extends to a block multiple, and one whose shards the block (4, 4, 8) tiles (see
#: the module docstring).
NUM_CELLS = (12, 12, 16)
TILED_CELLS = (8, 8, 16)

#: (grid, boundary, flux correction, fixed step) of the runs; ``SLOW_RUNS`` are deselected by default.
RUNS = {
    "open_fofc_step": (NUM_CELLS, _OPEN, True, True),
    "diode_fofc_cfl": (NUM_CELLS, _DIODE, True, False),
    "open_fofc_step_tiled": (TILED_CELLS, _OPEN, True, True),
    "periodic_fofc_step": ((16, 16, 8), _PERIODIC, True, True),
}
SLOW_RUNS = ("diode_fofc_cfl", "open_fofc_step_tiled")


def _num_ghost_cells(num_cells, split):
    """The smallest ghost layer of at least three (PPM) whose padded extent splits on every split axis."""
    num_ghost_cells = 3
    while any((cells + 2 * num_ghost_cells) % shards for cells, shards in zip(num_cells, split[1:])):
        num_ghost_cells += 1
    return num_ghost_cells


@pytest.fixture
def kernel_builds(monkeypatch):
    """
    Per build of the fused stage kernel its ``(reconstruction, shard layout)``, the halo of every sharded kernel call
    by reconstruction, and the reconstructions of the stages the integrators ran on the kernel; in a fresh trace (the
    jit caches are cleared before and after).
    """
    builds = []
    halos = {}
    stages = []
    build = stage_pallas._fv_stage_pallas_local
    sharded_call = stage_pallas._pallas_call_sharded
    fused_stage = fv_integrators._fv_stage_pallas

    def recording_build(*args, **kwargs):
        builds.append((kwargs["reconstruction"], kwargs.get("shard_layout")))
        return build(*args, **kwargs)

    def recording_sharded_call(local_build, *args, **kwargs):
        halos.setdefault(_closure_reconstruction(local_build), set()).add(tuple(kwargs["halo"]))
        return sharded_call(local_build, *args, **kwargs)

    def counting_stage(*args, **kwargs):
        stages.append(kwargs["reconstruction"])
        return fused_stage(*args, **kwargs)

    monkeypatch.setattr(stage_pallas, "_fv_stage_pallas_local", recording_build)
    monkeypatch.setattr(stage_pallas, "_pallas_call_sharded", recording_sharded_call)
    monkeypatch.setattr(fv_integrators, "_fv_stage_pallas", counting_stage)
    jax.clear_caches()
    yield builds, halos, stages
    jax.clear_caches()


def _closure_reconstruction(local_build):
    """The ``reconstruction`` the kernel build of ``_fv_stage_pallas_once`` closes over."""
    names = local_build.__code__.co_freevars
    return dict(zip(names, (cell.cell_contents for cell in local_build.__closure__))).get("reconstruction")


@pytest.mark.parametrize("split", list(SPLITS), ids=list(SPLITS))
@pytest.mark.parametrize(
    "run", [pytest.param(run, marks=[pytest.mark.slow] if run in SLOW_RUNS else []) for run in RUNS], ids=list(RUNS)
)
def test_sharded_run_equals_one_device(run, split, without_shardy, kernel_builds):
    """The PPM corrector runs in the fused kernel on the shards with a halo of three cells (with the shard layout on
    the ghost-cell layout) and the result equals one device to rounding."""
    num_cells, boundary, flux_correction, fixed_timestep = RUNS[run]
    periodic = boundary == _PERIODIC
    num_ghost_cells = None if periodic else _num_ghost_cells(num_cells, SPLITS[split])
    problem = _problem(
        num_cells,
        boundary,
        flux_correction,
        fixed_timestep,
        VL2,
        num_ghost_cells=num_ghost_cells,
        reconstruction=PIECEWISE_PARABOLIC,
    )
    config = problem[0]
    if periodic:
        assert config.boundary_handling == PERIODIC_ROLL
    else:
        assert config.boundary_handling == GHOST_CELLS and config.num_ghost_cells == num_ghost_cells
    builds, halos, stages = kernel_builds

    expected = _run(problem)
    assert PIECEWISE_PARABOLIC in stages
    assert all(layout is None for _, layout in builds)
    builds.clear()
    halos.clear()
    stages.clear()

    result = _run(problem, _sharding(SPLITS[split]))
    assert PIECEWISE_PARABOLIC in stages, "the four-device run took the native stages"
    assert PIECEWISE_PARABOLIC in {reconstruction for reconstruction, _ in builds}
    if not periodic:
        split_axes = {axis for axis, count in enumerate(SPLITS[split][1:]) if count > 1}
        assert builds and all(
            layout is not None and {axis for axis, entry in enumerate(layout) if entry is not None} == split_axes
            for _, layout in builds
        ), "the fused kernel ran without the shard layout"

    assert np.all(np.isfinite(result))
    assert np.any(result != np.asarray(problem[3]))
    difference = _relative_difference(result, expected)
    print(f"PPM {run} {split}: largest relative difference four devices vs one {difference:.3e}")
    assert difference < ROUNDING
    assert halos[PIECEWISE_PARABOLIC] == {(3, 3, 3)}, f"the PPM kernel exchanged halos {halos[PIECEWISE_PARABOLIC]}"


@pytest.mark.parametrize(
    "num_cells, boundary, num_ghost_cells, split",
    [
        pytest.param((8, 16, 8), _PERIODIC, None, (1, 4, 1, 1), id="periodic"),
        pytest.param((8, 8, 8), _DIODE, 4, (1, 8, 1, 1), id="diode", marks=pytest.mark.devices(8)),
    ],
)
def test_shards_thinner_than_the_stencil_run_natively(
    num_cells, boundary, num_ghost_cells, split, without_shardy, kernel_builds  # noqa: F811
):
    """Shards of two cells along x: with PPM (a halo of three cells) the stages run natively, with a warning, and the
    result equals one device; with PLM (a halo of two) the kernel runs, without the warning."""
    _, _, stages = kernel_builds

    def problem(reconstruction):
        return _problem(
            num_cells, boundary, True, num_ghost_cells=num_ghost_cells, reconstruction=reconstruction
        )

    expected = _run(problem(PIECEWISE_PARABOLIC))
    assert PIECEWISE_PARABOLIC in stages
    stages.clear()
    with pytest.warns(UserWarning, match="shards of 2 cells along spatial axis 0 .* thinner than the stencil reach 3"):
        result = _run(problem(PIECEWISE_PARABOLIC), _sharding(split))
    assert not stages
    difference = _relative_difference(result, expected)
    print(f"PPM on two-cell shards: largest relative difference to one device {difference:.3e}")
    assert difference < ROUNDING

    expected = _run(problem(PIECEWISE_LINEAR))
    stages.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _run(problem(PIECEWISE_LINEAR), _sharding(split))
    assert not [warning for warning in caught if "Finite-volume Pallas stage" in str(warning.message)]
    assert PIECEWISE_LINEAR in stages
    assert _relative_difference(result, expected) < ROUNDING
