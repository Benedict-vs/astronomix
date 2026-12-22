"""
The shard-layout path of the fused finite-volume stage kernel (fork feature F15, ``port/PORT_SPEC.md`` task FV2)
compiled for the GPU (``pallas_interpret=False``), in the production settings of the CGOLS finite-volume runs: 3D
hydrodynamics, VL2, HLLC, van Leer limited PLM, the first-order flux correction, diode boundaries, four ghost layers,
block (4, 4, 8), float32 and float64; and the same with AthenaPK's PPM in the corrector (fork feature F12, task FV3,
``CGOLS_FV_RECON=ppm``), whose kernel reads and exchanges three cells instead of two.

* ``test_emulated_shard_equals_native_stage``: runs on one device. ``_pallas_call_sharded`` calls the kernel build
  directly when the mesh has one device (as upstream), so a one-device mesh never reaches the layout path; the test
  builds the inputs of one shard of a two-way split along x as the wrapper does (the stage state and the correction
  mask with their halos from the neighbouring shard, wrapped around the box like the ring exchange; the base state
  without a halo; the aligning cells appended on the right; the halo is the stencil reach of the stage: 1 for the
  donor-cell predictor, 2 for the PLM and 3 for the PPM corrector), and calls the kernel build with the shard's layout
  (``shard_layout``, origin 0 and 15) inside the wrapper's shard context. Each shard is 15 cells long, which the
  block does not tile, so the wrapper appends an aligning cell. Against the native stage on the whole array: the
  failure codes are equal (no global ghost cell is flagged), the updated cells are equal where both are finite, a cell
  that is not finite on either side is flagged on both, and the global ghost cells the kernel writes keep their stage
  values. The CPU variant (interpret mode) runs in the default suite.
  The PPM case holds with HLLC, the only solver with which PPM takes the kernel.
* ``test_ppm_falls_back_to_native_without_hllc``: with HLL and HLLC_EINFELDT a PPM step on the Pallas backend runs the
  native stages and equals the native step bit for bit; the compiled kernel would not (``port/PORT_SPEC.md`` D13).
  With HLLC the same step takes the kernel.
* ``test_split_run_equals_one_device``: two fixed steps of the problem of ``test_vl2_sharded_ghost_cells.py`` on a
  real split over two (1, 2, 1, 1) or four (1, 2, 2, 1) devices, against one device; the fused kernel runs on the
  shards with their layout. Runs with several GPUs (HoreKa); the interpret variant on four CPU devices is slow.

On a CPU the GPU variants are skipped (``pytest.mark.gpu``).

    python -m pytest -m "" pytests/port/test_vl2_shard_layout_gpu.py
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

# astronomix constants
from astronomix import (
    DONOR_CELL,
    HLL,
    HLLC,
    HLLC_EINFELDT,
    NATIVE_JAX,
    PIECEWISE_LINEAR,
    PIECEWISE_PARABOLIC,
)

# astronomix functions
import astronomix._finite_volume._stage_pallas as stage_pallas
from astronomix._finite_volume._integrators import vl2_step
from astronomix._finite_volume._reconstruction_ppm import STENCIL_REACH
from astronomix._finite_volume._stage import _native_stage_from_primitive_base, _update_ghost_cells
from astronomix._pallas_helpers import _shard_alignment, _shard_context
from astronomix.time_stepping._utils import _pad

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# The problem, the runs and the fixtures of the interpret-mode tests of F15.
from test_vl2_sharded_ghost_cells import (  # noqa: E402
    _DIODE,
    BLOCK_SHAPE,
    TIME_STEP,
    _problem,
    _relative_difference,
    _run,
    _sharding,
    kernel_builds,  # noqa: F401 (a fixture)
    without_shardy,  # noqa: F401 (a fixture)
)

#: 22 x 10 x 16 cells, 30 x 18 x 24 with the four ghost layers: a two-way split along x gives shards of 15 cells, on
#: which the block (resolved as the wrapper does) holds fewer cells than a warp, so the wrapper appends a cell.
EMULATED_CELLS = (22, 10, 16)
NUM_GHOST_CELLS = 4
NUM_SHARDS = 2

#: Tolerances against the native stage (relative to each variable's largest magnitude), per precision.
TOLERANCES = {"float32": 2e-5, "float64": 1e-12}

#: Tolerances of a whole PPM step with the kernel. In float32 the failure code of one cell of the state can differ by
#: rounding, which changes the step by 3.8e-3 (CPU; 3e-7 on an H200).
STEP_TOLERANCES = {"float32": 1e-2, "float64": 1e-12}

#: The kernel compiled for the GPU, and the interpreted kernel on the CPU.
KERNELS = [
    pytest.param(False, marks=pytest.mark.gpu, id="gpu"),
    pytest.param(True, id="interpret"),
]
PRECISIONS = ["float32", "float64"]

#: The stages of the emulated shard: the reconstruction and whether the stage has a base state (the corrector).
STAGES = {
    "predictor": (DONOR_CELL, False),
    "corrector": (PIECEWISE_LINEAR, True),
    "ppm_corrector": (PIECEWISE_PARABOLIC, True),
}


def _with_kernel(config, interpret):
    """``config`` with the kernel compiled (``interpret`` False) or interpreted."""
    return config._replace(backend_config=config.backend_config._replace(pallas_interpret=interpret))


# -------------------------------------------------------------
# ==================== ↓ Emulated shard ↓ ======================
# -------------------------------------------------------------


def _shard_input(array, origin, extent, halo, aligning_cells):
    """
    The input of the shard at ``origin`` (``extent`` cells along x) as ``_pallas_call_sharded`` builds it: ``halo``
    cells of the neighbouring shards on both sides (wrapped around the box, as the ring exchange does), then
    ``aligning_cells`` copies of the last plane.
    """
    indices = np.arange(origin - halo, origin + extent + halo) % array.shape[1]
    local = array[:, indices]
    if aligning_cells:
        local = jnp.concatenate([local] + [local[:, -1:]] * aligning_cells, axis=1)
    return local


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("stage", list(STAGES))
@pytest.mark.parametrize("interpret", KERNELS)
def test_emulated_shard_equals_native_stage(interpret, stage, precision):
    """Both shards of a two-way split along x, with a correction mask that flags cells at the shard edge: the kernel
    with the shard's layout equals the native stage on the whole array."""
    reconstruction, corrector = STAGES[stage]
    with jax.enable_x64(precision == "float64"):
        config, params, registered_variables, state = _problem(
            EMULATED_CELLS,
            _DIODE,
            True,
            num_ghost_cells=NUM_GHOST_CELLS,
            reconstruction=PIECEWISE_PARABOLIC if reconstruction == PIECEWISE_PARABOLIC else PIECEWISE_LINEAR,
        )
        config = _with_kernel(config, interpret)
        assert config.num_ghost_cells == NUM_GHOST_CELLS
        assert config.solver_config.riemann_solver == HLLC
        stage_state = _update_ghost_cells(_pad(state, config), config, params, registered_variables)
        # The run takes the fused stage on one device (the block tiles the interior).
        assert stage_pallas._fv_stage_pallas_supported(stage_state, config)
        dtype = stage_state.dtype
        assert dtype == jnp.dtype(precision)
        spatial_shape = stage_state.shape[1:]
        rng = np.random.default_rng(3)
        ghosts = NUM_GHOST_CELLS
        interior = tuple(slice(ghosts, extent - ghosts) for extent in spatial_shape)
        is_interior = np.zeros(spatial_shape, bool)
        is_interior[interior] = True

        # Flagged cells everywhere in the interior, the shard edge (x = 14, 15) included.
        mask = np.where(is_interior & (rng.uniform(size=spatial_shape) < 0.05), 1.0, 0.0)
        mask[(slice(14, 16),) + interior[1:]] = 1.0
        mask = jnp.asarray(mask[None], dtype)
        base_state = None
        if corrector:
            base_state = stage_state * (1.0 + 0.01 * jnp.asarray(rng.uniform(-1.0, 1.0, stage_state.shape), dtype))
        halo = STENCIL_REACH[reconstruction]

        expected_state, expected_codes = (
            np.asarray(array)
            for array in jax.jit(
                lambda stage, base, mask: _native_stage_from_primitive_base(
                    stage,
                    stage if base is None else base,
                    TIME_STEP,
                    reconstruction,
                    0.0,
                    1.0,
                    params.gamma,
                    config,
                    params,
                    registered_variables,
                    correction_mask=mask,
                )
            )(stage_state, base_state, mask)
        )

        # The shard as the wrapper lays it out.
        global_extent = spatial_shape[0]
        extent = global_extent // NUM_SHARDS
        block_shape = stage_pallas._fv_stage_block_shape(stage_state, config)[:3]
        aligning_cells = _shard_alignment((extent,) + spatial_shape[1:], block_shape, {0})[0]
        assert aligning_cells > 0, "the shard needs no aligning cells, the test sees too little"
        shard_shape = (extent + aligning_cells,) + spatial_shape[1:]

        @jax.jit
        def shard_stage(stage, base, mask, origin):
            with _shard_context((shard_shape, None)):
                return stage_pallas._fv_stage_pallas_local(
                    stage,
                    base,
                    mask,
                    TIME_STEP,
                    0.0,
                    1.0,
                    params.gamma,
                    params.minimum_density,
                    params.minimum_pressure,
                    reconstruction=reconstruction,
                    report_failures=True,
                    config=config,
                    registered_variables=registered_variables,
                    shard_layout=((origin, global_extent), None, None),
                )

        tolerance = TOLERANCES[precision]
        for shard in range(NUM_SHARDS):
            origin = shard * extent
            result_state, result_codes = (
                np.asarray(array)[:, :extent]
                for array in shard_stage(
                    _shard_input(stage_state, origin, extent, halo, aligning_cells),
                    None if base_state is None else _shard_input(base_state, origin, extent, 0, aligning_cells),
                    _shard_input(mask, origin, extent, halo, aligning_cells),
                    jnp.asarray(origin, jnp.int32),
                )
            )
            cells = slice(origin, origin + extent)
            shard_interior = is_interior[cells]
            # The failure codes: none in a global ghost cell, the native ones elsewhere.
            assert np.all(result_codes[0][~shard_interior] == 0)
            mismatches = int(np.sum(result_codes[0] != expected_codes[0][cells]))
            assert mismatches <= (0 if precision == "float64" else 2), f"{mismatches} failure codes differ"
            # The updated cells. On this cold gas (pressure 1e-7, Mach numbers of hundreds) the PPM face states of
            # some cells that the mask does not flag overshoot to a negative pressure, and their update is not a
            # number. Which values of such a cell are finite depends on the backend: the floors of the conversion are
            # ``max(value, floor)``, which is NaN for a NaN natively and in the interpreted kernel, and the floor in
            # the compiled one (Triton's max returns the operand that is a number; ``port/PORT_SPEC.md`` D13). So a
            # cell that is not finite on either side must carry a failure code on both, with which a step corrects it,
            # and every other cell must agree, flagged or not.
            result_cells = result_state[:, shard_interior]
            expected_cells = expected_state[:, cells][:, shard_interior]
            finite = np.all(np.isfinite(result_cells) & np.isfinite(expected_cells), axis=0)
            assert reconstruction == PIECEWISE_PARABOLIC or np.all(finite)
            assert np.all(result_codes[0][shard_interior][~finite] > 0), "the kernel misses a cell that is not finite"
            assert np.all(expected_codes[0][cells][shard_interior][~finite] > 0)
            difference = _relative_difference(result_cells[:, finite], expected_cells[:, finite])
            print(f"shard {shard}: largest relative difference to the native stage {difference:.2e}")
            assert difference < tolerance
            # The global ghost cells along x that the kernel writes (y and z interior) keep their stage values.
            written_ghosts = np.zeros(shard_interior.shape, bool)
            written_ghosts[(slice(None),) + interior[1:]] = True
            written_ghosts &= ~shard_interior
            assert np.any(written_ghosts) == (shard in (0, NUM_SHARDS - 1))
            np.testing.assert_array_equal(
                result_state[:, written_ghosts], np.asarray(stage_state)[:, cells][:, written_ghosts]
            )


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize(
    "interpret, riemann_solver",
    [
        pytest.param(False, HLL, marks=pytest.mark.gpu, id="gpu-hll"),
        pytest.param(False, HLLC_EINFELDT, marks=pytest.mark.gpu, id="gpu-hllc_einfeldt"),
        pytest.param(False, HLLC, marks=pytest.mark.gpu, id="gpu-hllc"),
        pytest.param(True, HLL, id="interpret-hll"),
        pytest.param(True, HLLC_EINFELDT, id="interpret-hllc_einfeldt"),
        pytest.param(True, HLLC, marks=pytest.mark.slow, id="interpret-hllc"),
    ],
)
def test_ppm_falls_back_to_native_without_hllc(interpret, riemann_solver, precision, kernel_builds):  # noqa: F811
    """One PPM step of the cold test state, whose face states overshoot, on the Pallas backend against the native
    backend: the native stages bit for bit with HLL and HLLC_EINFELDT, the kernel to rounding with HLLC."""
    _, stages = kernel_builds
    with jax.enable_x64(precision == "float64"):
        config, params, registered_variables, state = _problem(
            EMULATED_CELLS, _DIODE, True, num_ghost_cells=NUM_GHOST_CELLS, reconstruction=PIECEWISE_PARABOLIC
        )
        config = _with_kernel(config, interpret)
        config = config._replace(
            solver_config=config.solver_config._replace(riemann_solver=riemann_solver),
            gravity_config=config.gravity_config._replace(external_potential=False, gravity=False),
        )
        native_config = config._replace(backend_config=config.backend_config._replace(backend=NATIVE_JAX))
        state = _pad(state, config)

        def step(config):
            return np.asarray(vl2_step(state, TIME_STEP, params.gamma, config, params, None, registered_variables))

        expected = step(native_config)
        assert not stages and np.all(np.isfinite(expected))
        if riemann_solver == HLLC:
            result = step(config)
            assert stages, "the step did not take the fused kernel"
            difference = _relative_difference(result, expected)
            print(f"{precision}: largest relative difference of the step with the kernel {difference:.2e}")
            assert difference < STEP_TOLERANCES[precision]
        else:
            with pytest.warns(UserWarning, match="HLLC Riemann solver only"):
                result = step(config)
            assert not stages, "the step took the fused kernel"
            np.testing.assert_array_equal(result, expected)


# -------------------------------------------------------------
# ==================== ↑ Emulated shard ↑ ======================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ===================== ↓ A real split ↓ =======================
# -------------------------------------------------------------

#: 22^2 x 16 cells, 30^2 x 24 with the ghost cells: shards of 15 cells along each split axis (aligning cells).
SPLIT_CELLS = (22, 22, 16)

#: The splits by device count.
SPLITS = {
    2: pytest.param((1, 2, 1, 1), marks=pytest.mark.devices(2), id="1x2x1x1"),
    4: pytest.param((1, 2, 2, 1), marks=pytest.mark.devices(4), id="1x2x2x1"),
}

#: Tolerances of a split run against one device, per precision.
SPLIT_TOLERANCES = {"float32": 1e-5, "float64": 1e-10}


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("reconstruction", [PIECEWISE_LINEAR, PIECEWISE_PARABOLIC], ids=["plm", "ppm"])
@pytest.mark.parametrize("split", list(SPLITS.values()))
@pytest.mark.parametrize(
    "interpret",
    [pytest.param(False, marks=pytest.mark.gpu, id="gpu"), pytest.param(True, marks=pytest.mark.slow, id="interpret")],
)
def test_split_run_equals_one_device(interpret, split, reconstruction, precision, without_shardy, kernel_builds):
    """Two fixed steps with the flux correction and gravity, with the PLM or the PPM corrector: the fused kernel runs
    on the shards with their layout and the result equals one device."""
    layouts, _ = kernel_builds
    with jax.enable_x64(precision == "float64"):
        config, params, registered_variables, state = _problem(
            SPLIT_CELLS, _DIODE, True, num_ghost_cells=NUM_GHOST_CELLS, reconstruction=reconstruction
        )
        config = _with_kernel(config, interpret)._replace(num_timesteps=2)
        params = params._replace(t_end=2 * TIME_STEP)
        assert config.backend_config.pallas_block_shape == BLOCK_SHAPE
        problem = (config, params, registered_variables, state)
        expected = _run(problem)
        layouts.clear()
        result = _run(problem, _sharding(split))
    assert layouts and all(layout is not None for layout in layouts), "the split run did not take the layout path"
    assert np.all(np.isfinite(result))
    difference = _relative_difference(result, expected)
    print(f"{split} {precision}: largest relative difference to one device {difference:.2e}")
    assert difference < SPLIT_TOLERANCES[precision]


# -------------------------------------------------------------
# ===================== ↑ A real split ↑ =======================
# -------------------------------------------------------------
