"""
The per-step diagnostics monitor of the port (``port/PORT_SPEC.md``, decision D10, feature F16).

* The host printer writes the fork's lines character for character (``golden/diagnostics_lines.txt``, written by
  ``make_golden_diagnostics_lines.py`` from the fork), and a Sod run writes lines with the same fields and format as
  the fork's run and numbers that differ only in the last digits.
* The reductions are right on states built by hand: the location of the maximum density (the first cell in C order,
  in interior indices, also in a ghost cell), the interior mass and its change between lines, the NaN flag, the
  pressure of a barotropic gas, an infinite value and the MHD fields (max |B|, min beta, the divergence of the face
  field in the cells at least three cells inside the ghost layer, in 1D from a padded copy of the face field).
* The percentage is ``t / t_end``; a 1D finite-difference MHD run with open boundaries and the monitor on every step
  compiles (in a separate process with a timeout) and ends in the state of the run without the monitor.
* ``integrate`` calls the monitor after every step or every n-th step in each loop backend.
* A 3D finite-difference hydro run, a 3D finite-difference MHD run and a 3D VL2 run on one device and split over
  four CPU devices: the monitor changes no bit of the final state, and the two device layouts report the same
  reductions to rounding. The compiled four-device program with the monitor has no all-gather or all-to-all that
  the program without it does not have, the monitor adds only all-reduces of a few scalars (and, for MHD, the
  halo exchange of the divergence stencil, at most three cell layers), and it uses no ``argmax``.

    JAX_PLATFORMS=cpu python -m pytest pytests/port/test_diagnostics_monitor.py
"""

# general
import importlib
import os
import re
import subprocess
import sys
import textwrap
from collections import Counter

# testing
import pytest

# jax
import jax
import jax.numpy as jnp
from jax.sharding import AxisType, NamedSharding, PartitionSpec

# numerics
import numpy as np

# astronomix constants
from astronomix import (
    FINITE_DIFFERENCE,
    FINITE_VOLUME,
    NATIVE_JAX,
    OPEN_BOUNDARY,
    PERIODIC_BOUNDARY,
    TO_DISK,
)
from astronomix.option_classes.simulation_config import (
    GHOST_CELLS,
    ISOTHERMAL,
    PERIODIC_ROLL,
    VL2,
)

# astronomix containers
from astronomix import (
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    FVSolverConfig,
    SimulationConfig,
    SimulationParams,
)

# astronomix functions
from astronomix import (
    construct_primitive_state,
    finalize_config,
    get_helper_data,
    get_registered_variables,
    time_integration,
)
from astronomix._pallas_helpers import pallas_mesh_context
from astronomix._spatial_operators._differencing import _interface_field_divergence, finite_difference_int6
from astronomix.data_classes.simulation_helper_data import _helper_data_requirements
from astronomix.test_setups.hydrodynamics.shock_tube1D import setup_sod_shock_tube
from astronomix.time_stepping import _diagnostics_monitor, _progress_bar
from astronomix.time_stepping._diagnostics_monitor import (
    _reset_diagnostics_log,
    _show_diagnostics,
    build_diagnostics_monitor,
    diagnostic_reductions,
)
from astronomix.time_stepping._step_params import _place_params_on_mesh
from astronomix.time_stepping._time_loop import (
    ADAPTIVE_CHECKPOINTED,
    ADAPTIVE_WHILE,
    FIXED_STEP,
    integrate,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from _backend_rule import assert_bitwise_on_cpu, largest_per_variable  # noqa: E402
from _diagnostics_line_cases import PRINTER_CASES, SOD_RUNS, SOD_TAIL  # noqa: E402

GOLDEN_PATH = os.path.join(_HERE, "golden", "diagnostics_lines.txt")
_REPOSITORY = os.path.dirname(os.path.dirname(_HERE))

# the module (the package re-exports the function under the same name)
time_integration_module = importlib.import_module("astronomix.time_stepping.time_integration")
_NATIVE = BackendConfig(backend=NATIVE_JAX)


@pytest.fixture(autouse=True)
def _rank_0_and_a_fresh_log(monkeypatch):
    """Every test prints as rank 0 and starts with a fresh mass change and stdout throttle."""
    monkeypatch.setattr(_progress_bar, "_is_primary_cache", [True])
    _reset_diagnostics_log()
    yield
    _reset_diagnostics_log()


# -----------------------------------------------------------------------------
# The line format against the fork's
# -----------------------------------------------------------------------------


def _golden():
    """The golden file as ``{section: (number of lines or None, {line number: line})}``."""
    sections = {}
    with open(GOLDEN_PATH) as golden:
        for line in golden.read().splitlines():
            if line.startswith("## "):
                parts = line.split()
                name = parts[1]
                sections[name] = (int(parts[2]) if len(parts) > 2 else None, {})
                lines = sections[name][1]
            elif sections[name][0] is None:
                lines[len(lines)] = line
            else:
                index, text = line.split(" ", 1)
                lines[int(index)] = text
    return sections


_NUMBER = r"[-+]?(?:nan|inf|\d+\.\d+e[-+]\d+)"
_FIELD = re.compile(r"(t|min_rho|min_P|max\|v\||max_T\(code\)|max_rho|mass|dM|max\|B\||min_beta|divB)="
                    rf"({_NUMBER}|n/a)")


def _skeleton(line):
    """The line with every number replaced by ``#`` (the format and the fields, not the values)."""
    line = re.sub(r"@\([-\d,]+\)", "@(#)", line)
    line = re.sub(r"^\[\s*\d+\.\d%\]", "[#%]", line)
    return re.sub(rf"(?<==){_NUMBER}", "#", line)


def _values(line):
    """The numbers of a line: its fields, the percentage and the location of the maximum density."""
    values = {name: (None if value == "n/a" else float(value)) for name, value in _FIELD.findall(line)}
    percentage = re.match(r"^\[\s*(\d+\.\d)%\]", line)
    values["pct"] = float(percentage.group(1)) if percentage else None
    values["location"] = tuple(int(i) for i in re.search(r"@\(([-\d,]+)\)", line).group(1).split(","))
    return values


def test_printer_lines_equal_the_fork(tmp_path, monkeypatch):
    log_path = tmp_path / "diag.log"
    monkeypatch.setenv("ASTRONOMIX_DIAG_LOG", str(log_path))
    for args, kwargs in PRINTER_CASES:
        _show_diagnostics(*args, **kwargs)
    _, expected = _golden()["printer"]
    assert log_path.read_text().splitlines() == [expected[i] for i in range(len(expected))]


@pytest.mark.parametrize("name", list(SOD_RUNS))
def test_sod_lines_match_the_fork(tmp_path, monkeypatch, name):
    log_path = tmp_path / "diag.log"
    monkeypatch.setenv("ASTRONOMIX_DIAG_LOG", str(log_path))
    config = SimulationConfig(num_cells=200, monitor_diagnostics=True, **SOD_RUNS[name])
    registered_variables = get_registered_variables(config)
    state, config, params = setup_sod_shock_tube(
        config, registered_variables, SimulationParams(), get_helper_data(config)
    )
    time_integration(state, config, params, registered_variables).block_until_ready()
    jax.effects_barrier()
    lines = log_path.read_text().splitlines()

    count, expected = _golden()[name]
    # the same step count, up to a step or two of a later upstream change of the numerics
    assert abs(len(lines) - count) <= 2, (len(lines), count)
    for index, golden_line in expected.items():
        line = lines[index] if index < count - SOD_TAIL else lines[index - count]  # the tail counted from the end
        assert _skeleton(line) == _skeleton(golden_line), (line, golden_line)
        ours, port = _values(golden_line), _values(line)
        np.testing.assert_allclose(port["t"], ours["t"], rtol=1e-5)
        for field in ("min_rho", "min_P", "max|v|", "max_T(code)", "max_rho"):
            np.testing.assert_allclose(port[field], ours[field], rtol=1e-3, err_msg=field)
        np.testing.assert_allclose(port["mass"], ours["mass"], rtol=1e-5)
        if ours["dM"] is None:
            assert port["dM"] is None
        else:
            assert abs(port["dM"]) <= 2e-7 and abs(ours["dM"]) <= 2e-7
        # the maximum is a plateau of equal values: its first cell may move by one with the rounding
        assert abs(port["location"][0] - ours["location"][0]) <= 1
        if ours["pct"] is not None:
            assert abs(port["pct"] - ours["pct"]) <= 0.1


def test_disk_segments_print_every_step_without_percentage(tmp_path, monkeypatch, capsys):
    """TO_DISK: the segments run with the progress bar off, so the lines carry no percentage (a segment's t_end is
    not the run's) and stdout is not throttled, as in the fork; the mass change continues across the segments."""
    log_path = tmp_path / "diag.log"
    monkeypatch.setenv("ASTRONOMIX_DIAG_LOG", str(log_path))
    config = SimulationConfig(
        num_cells=100, monitor_diagnostics=True, progress_bar=True,
        snapshot_storage_mode=TO_DISK, snapshot_storage_path=str(tmp_path / "checkpoints"), num_snapshots=2,
    )
    registered_variables = get_registered_variables(config)
    state, config, params = setup_sod_shock_tube(
        config, registered_variables, SimulationParams(t_end=0.05), get_helper_data(config)
    )
    params = params._replace(t_end=0.05)
    np.asarray(time_integration(state, config, params, registered_variables))
    jax.effects_barrier()
    lines = log_path.read_text().splitlines()
    printed = [line for line in capsys.readouterr().out.splitlines() if "[diag]" in line]
    assert len(lines) > 10 and printed == lines
    assert all(line.startswith("[diag] t=") for line in lines)
    assert [line.split("dM=")[1] for line in lines].count("n/a") == 1
    times = [_values(line)["t"] for line in lines]
    assert times == sorted(times) and abs(times[-1] - 0.05) < 1e-6
    assert any(abs(t - 0.025) < 1e-7 for t in times)  # the end of the first segment


# -----------------------------------------------------------------------------
# The reductions on states built by hand
# -----------------------------------------------------------------------------


def _hydro_config(boundary_handling=GHOST_CELLS, **options):
    """A 3D finite-difference hydro configuration on 6 x 5 x 4 cells (two ghost cells or none), dx = 0.5."""
    num_ghost_cells = 2 if boundary_handling == GHOST_CELLS else 0
    config = SimulationConfig(
        dimensionality=3, num_cells=6, backend_config=_NATIVE, **options,
    )
    return config._replace(
        boundary_handling=boundary_handling, num_ghost_cells=num_ghost_cells, grid_spacing=0.5,
    )


def _padded_state(registered_variables, shape, seed=0):
    """A positive random state of ``shape`` (cells) with every registered row."""
    rng = np.random.default_rng(seed)
    state = rng.uniform(0.5, 1.5, size=(registered_variables.num_vars,) + shape).astype(np.float32)
    return state


@pytest.mark.parametrize("boundary_handling", [GHOST_CELLS, PERIODIC_ROLL], ids=["ghost-cells", "periodic-roll"])
def test_reductions_of_a_hydro_state(boundary_handling):
    config = _hydro_config(boundary_handling)
    registered_variables = get_registered_variables(config)
    g = config.num_ghost_cells
    shape = (6 + 2 * g, 5 + 2 * g, 4 + 2 * g)
    state = _padded_state(registered_variables, shape)
    rho = registered_variables.density_index
    # two cells share the maximum: the first in C order counts
    state[rho][g + 3, g + 1, g + 2] = 9.0
    state[rho][g + 4, g + 0, g + 0] = 9.0
    reductions = jax.jit(lambda s: diagnostic_reductions(s, config, SimulationParams(), registered_variables))(
        jnp.asarray(state)
    )

    velocity = registered_variables.velocity_index
    pressure = state[registered_variables.pressure_index]
    interior = (slice(g, shape[0] - g), slice(g, shape[1] - g), slice(g, shape[2] - g))
    assert float(reductions["min_density"]) == state[rho].min()
    assert float(reductions["max_density"]) == 9.0
    np.testing.assert_array_equal(np.asarray(reductions["max_density_index"]), [3, 1, 2])
    assert float(reductions["min_pressure"]) == pressure.min()
    np.testing.assert_allclose(float(reductions["max_temperature"]), (pressure / state[rho]).max(), rtol=1e-6)
    speed = np.sqrt(state[velocity.x] ** 2 + state[velocity.y] ** 2 + state[velocity.z] ** 2).max()
    np.testing.assert_allclose(float(reductions["max_speed"]), speed, rtol=1e-6)
    np.testing.assert_allclose(float(reductions["total_mass"]), state[rho][interior].sum() * 0.5**3, rtol=1e-6)
    assert not bool(reductions["has_nan"])
    assert "max_magnetic_field" not in reductions

    # the maximum in a ghost cell: negative or past-the-end interior indices
    if g:
        state[rho][0, shape[1] - 1, 1] = 20.0
        # a ghost cell does not count for the mass, a NaN in any row trips the flag
        state[registered_variables.pressure_index][0, 0, 0] = np.nan
        reductions = diagnostic_reductions(jnp.asarray(state), config, SimulationParams(), registered_variables)
        np.testing.assert_array_equal(np.asarray(reductions["max_density_index"]), [-g, 5 + g - 1, 1 - g])
        np.testing.assert_allclose(float(reductions["total_mass"]), state[rho][interior].sum() * 0.5**3, rtol=1e-6)
        assert bool(reductions["has_nan"])


def test_an_infinite_value_trips_the_flag():
    config = _hydro_config()
    registered_variables = get_registered_variables(config)
    state = _padded_state(registered_variables, (10, 9, 8))
    state[registered_variables.velocity_index.y][4, 3, 2] = -np.inf
    reductions = diagnostic_reductions(jnp.asarray(state), config, SimulationParams(), registered_variables)
    assert bool(reductions["has_nan"])


def test_barotropic_gas_reports_the_pressure_of_its_law():
    config = _hydro_config(equation_of_state=ISOTHERMAL)
    registered_variables = get_registered_variables(config)
    assert registered_variables.pressure_index == -1
    params = SimulationParams(isothermal_sound_speed=2.0)
    state = _padded_state(registered_variables, (10, 9, 8))
    reductions = diagnostic_reductions(jnp.asarray(state), config, params, registered_variables)
    rho = state[registered_variables.density_index]
    np.testing.assert_allclose(float(reductions["min_pressure"]), 4.0 * rho.min(), rtol=1e-6)
    np.testing.assert_allclose(float(reductions["max_temperature"]), 4.0, rtol=1e-6)


def test_mass_change_on_the_line(tmp_path, monkeypatch, capsys):
    log_path = tmp_path / "diag.log"
    monkeypatch.setenv("ASTRONOMIX_DIAG_LOG", str(log_path))
    location = np.array([1, 2, 3], np.int32)
    for mass in (2.0, 2.5, 2.25):
        _show_diagnostics(0.1, 1.0, 1.0, 1.0, 1.0, False, 3.0, location, total_mass=np.float32(mass))
    _reset_diagnostics_log()  # a new run
    _show_diagnostics(0.1, 1.0, 1.0, 1.0, 1.0, False, 3.0, location, total_mass=np.float32(7.0))
    lines = log_path.read_text().splitlines()
    assert [line.split("dM=")[1] for line in lines] == ["n/a", "+5.000e-01", "-2.500e-01", "n/a"]
    assert all("mass=" in line and "@(1,2,3)" in line for line in lines)
    # stdout is not a terminal here and the lines carry no percentage: every line is printed
    assert capsys.readouterr().out.count("[diag]") == 4


def test_status_lines_are_throttled_on_a_non_terminal(tmp_path, monkeypatch, capsys):
    log_path = tmp_path / "diag.log"
    monkeypatch.setenv("ASTRONOMIX_DIAG_LOG", str(log_path))
    monkeypatch.setenv("ASTRONOMIX_STATUS_EVERY_PCT", "10")
    location = np.array([0], np.int32)
    fractions = np.linspace(0.0, 0.299, 30)
    for fraction in fractions:
        _show_diagnostics(fraction, 1.0, 1.0, 1.0, 1.0, False, 1.0, location, fraction)
    _show_diagnostics(0.3, np.nan, 1.0, 1.0, 1.0, True, 1.0, location, 0.3)
    printed = capsys.readouterr().out.splitlines()
    # one line per 10 % bucket on stdout, the NaN line always; every line in the log
    assert len(printed) == 3 + 1 and printed[-1].endswith("<-- NaN/inf!")
    assert len(log_path.read_text().splitlines()) == 31


def test_other_ranks_print_nothing(tmp_path, monkeypatch, capsys):
    log_path = tmp_path / "diag.log"
    monkeypatch.setenv("ASTRONOMIX_DIAG_LOG", str(log_path))
    monkeypatch.setattr(_progress_bar, "_is_primary_cache", [False])
    _show_diagnostics(0.1, 1.0, 1.0, 1.0, 1.0, True, 3.0, np.array([0], np.int32), total_mass=1.0)
    assert capsys.readouterr().out == ""
    assert not log_path.exists()


def _mhd_reductions(dimensionality, num_cells, num_ghost_cells, face_fields, boundary_handling=GHOST_CELLS):
    config = SimulationConfig(dimensionality=dimensionality, num_cells=num_cells, mhd=True, backend_config=_NATIVE)
    config = config._replace(num_ghost_cells=num_ghost_cells, grid_spacing=0.25, boundary_handling=boundary_handling)
    registered_variables = get_registered_variables(config)
    shape = (num_cells + 2 * num_ghost_cells,) * dimensionality
    state = _padded_state(registered_variables, shape, seed=3)
    face = registered_variables.interface_magnetic_field_index
    for axis, field in enumerate(face_fields(shape)):
        state[face[axis]] = field
    reductions = diagnostic_reductions(jnp.asarray(state), config, SimulationParams(), registered_variables)
    return reductions, state, registered_variables, config


def test_mhd_reductions():
    # a uniform face field has no divergence anywhere
    uniform = lambda shape: [np.full(shape, value, np.float32) for value in (0.3, -0.2, 0.1)]  # noqa: E731
    reductions, state, registered_variables, _ = _mhd_reductions(3, 12, 2, uniform)
    magnetic = registered_variables.magnetic_index
    magnetic_pressure = 0.5 * (state[magnetic.x] ** 2 + state[magnetic.y] ** 2 + state[magnetic.z] ** 2)
    np.testing.assert_allclose(float(reductions["max_magnetic_field"]), np.sqrt(2 * magnetic_pressure.max()),
                               rtol=1e-6)
    np.testing.assert_allclose(
        float(reductions["min_plasma_beta"]), (state[registered_variables.pressure_index] / magnetic_pressure).min(),
        rtol=1e-6,
    )
    assert float(reductions["relative_divergence"]) == 0.0

    # one perturbed face: its divergence counts in the deep interior (>= g + 3 cells from the faces) only
    def bumped(where):
        def fields(shape):
            fields = uniform(shape)
            fields[0][where] += 1.0
            return fields
        return fields

    g = 2
    deep = (g + 3 + 2, 8, 8)
    reductions, state, registered_variables, config = _mhd_reductions(3, 12, g, bumped(deep))
    face = registered_variables.interface_magnetic_field_index
    divergence = np.abs(np.asarray(_interface_field_divergence(
        jnp.asarray(state[face.x]), jnp.asarray(state[face.y]), jnp.asarray(state[face.z]), config.grid_spacing,
    )))
    n = state.shape[1]
    inside = divergence[g + 3:n - g - 3, g + 3:n - g - 3, g + 3:n - g - 3].max()
    assert inside > 0.0
    np.testing.assert_allclose(
        float(reductions["relative_divergence"]),
        inside * config.grid_spacing / float(reductions["max_magnetic_field"]),
        rtol=1e-6,
    )
    shallow = (1, 8, 8)  # within three cells of the ghost layer: not counted (its stencil reaches x <= 3 only)
    reductions, *_ = _mhd_reductions(3, 12, g, bumped(shallow))
    assert float(reductions["relative_divergence"]) == 0.0

    # 2D: the derivatives along the two grid axes
    reductions, state, registered_variables, config = _mhd_reductions(2, 16, g, lambda shape: [
        np.random.default_rng(axis).normal(size=shape).astype(np.float32) for axis in range(3)
    ])
    face = registered_variables.interface_magnetic_field_index
    divergence = np.abs(np.asarray(
        finite_difference_int6(jnp.asarray(state[face.x]), axis=0) / config.grid_spacing
        + finite_difference_int6(jnp.asarray(state[face.y]), axis=1) / config.grid_spacing
    ))
    n = state.shape[1]
    np.testing.assert_allclose(
        float(reductions["relative_divergence"]),
        divergence[g + 3:n - g - 3, g + 3:n - g - 3].max() * config.grid_spacing
        / float(reductions["max_magnetic_field"]),
        rtol=1e-5,
    )


@pytest.mark.parametrize("boundary_handling", [GHOST_CELLS, PERIODIC_ROLL], ids=["ghost-cells", "periodic-roll"])
def test_mhd_divergence_in_1d(boundary_handling):
    """1D takes the stencil from a padded copy of the face field: the same values as the stencil on the field itself
    (periodic rolls) in every cell the monitor reports, also where the rolls wrap around the box."""
    g = 2 if boundary_handling == GHOST_CELLS else 0
    n = 16 + 2 * g

    def check(face_fields):
        reductions, state, registered_variables, config = _mhd_reductions(1, 16, g, face_fields, boundary_handling)
        face_x = state[registered_variables.interface_magnetic_field_index.x]
        divergence = np.abs(np.asarray(finite_difference_int6(jnp.asarray(face_x), axis=0)))
        np.testing.assert_allclose(
            float(reductions["relative_divergence"]),
            divergence[g + 3:n - g - 3].max() / float(reductions["max_magnetic_field"]),
            rtol=1e-6,
        )
        return float(reductions["relative_divergence"])

    assert check(lambda shape: [np.random.default_rng(axis).normal(size=shape).astype(np.float32)
                                for axis in range(3)]) > 0.0

    # one perturbed face at each position, the edges of the padded box included
    def bumped(position):
        def fields(shape):
            fields = [np.full(shape, value, np.float32) for value in (0.3, -0.2, 0.1)]
            fields[0][position] += 1.0
            return fields
        return fields

    # the faces g .. n - g - 2 reach a reported cell
    assert sum(check(bumped(position)) > 0.0 for position in range(n)) == n - 2 * g - 1


_OPEN_1D_FD_MHD_RUNS = """
    import sys
    import jax
    import jax.numpy as jnp
    import numpy as np
    from astronomix import (
        FINITE_DIFFERENCE, OPEN_BOUNDARY, BoundarySettings1D, SimulationConfig, SimulationParams,
        construct_primitive_state, finalize_config, get_registered_variables, time_integration,
    )

    num_cells = 32
    x = (jnp.arange(num_cells) + 0.5) / num_cells
    ones = jnp.ones(num_cells)
    for monitor in (False, True):
        config = SimulationConfig(
            solver_mode=FINITE_DIFFERENCE, mhd=True, dimensionality=1, num_cells=num_cells,
            boundary_settings=BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY), monitor_diagnostics=monitor,
        )
        registered_variables = get_registered_variables(config)
        state = construct_primitive_state(
            config, registered_variables,
            density=1.0 + 0.5 * jnp.sin(2.0 * jnp.pi * x), velocity_x=0.3 * ones, velocity_y=0.2 * ones,
            velocity_z=0.9 * ones, gas_pressure=1.0 + 0.2 * jnp.cos(2.0 * jnp.pi * x),
            magnetic_field_x=0.5 * ones, magnetic_field_y=0.2 * jnp.sin(2.0 * jnp.pi * x), magnetic_field_z=0.0 * ones,
        )
        config = finalize_config(config, state.shape)
        final = time_integration(state, config, SimulationParams(t_end=0.05, C_cfl=0.8), registered_variables)
        np.save(f"{sys.argv[1]}/monitor_{monitor}.npy", np.asarray(final))
    jax.effects_barrier()
"""


def test_open_1d_fd_mhd_run(tmp_path):
    """A 1D finite-difference MHD run with open boundaries and the monitor on every step compiles (once it did
    not: XLA:CPU fused the ghost fill, the rolls of the divergence stencil and the mask into a kernel LLVM never
    finished) and ends in the state of the run without the monitor. In a fresh process with a timeout, so that a
    hanging compile fails this test instead of blocking the suite; without ``XLA_FLAGS``, at the default
    optimisation level of XLA:CPU."""
    log_path = tmp_path / "diag.log"
    environment = dict(os.environ, JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="", ASTRONOMIX_DIAG_LOG=str(log_path))
    environment.pop("XLA_FLAGS", None)
    environment["PYTHONPATH"] = os.pathsep.join(
        [_REPOSITORY] + [path for path in environment.get("PYTHONPATH", "").split(os.pathsep) if path]
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(_OPEN_1D_FD_MHD_RUNS), str(tmp_path)],
            env=environment, capture_output=True, text=True, timeout=180,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("the 1D FD MHD run with open boundaries and the monitor did not finish in 180 s")
    assert result.returncode == 0, result.stderr[-4000:]
    np.testing.assert_array_equal(np.load(tmp_path / "monitor_True.npy"), np.load(tmp_path / "monitor_False.npy"))
    lines = log_path.read_text().splitlines()
    assert len(lines) >= 3 and all(line.startswith("[diag] t=") and "  divB=" in line for line in lines)


def test_percentage_is_t_over_t_end(tmp_path, monkeypatch):
    """The percentage on the line is ``t / t_end`` (as in the fork), also for a run that starts at ``t_start > 0``."""
    log_path = tmp_path / "diag.log"
    monkeypatch.setenv("ASTRONOMIX_DIAG_LOG", str(log_path))
    config = SimulationConfig(num_cells=50, monitor_diagnostics=True, progress_bar=True)
    registered_variables = get_registered_variables(config)
    state, config, params = setup_sod_shock_tube(
        config, registered_variables, SimulationParams(), get_helper_data(config)
    )
    params = params._replace(t_start=0.1, t_end=0.15)
    np.asarray(time_integration(state, config, params, registered_variables))
    jax.effects_barrier()
    lines = log_path.read_text().splitlines()
    assert len(lines) >= 3
    for line in lines:
        values = _values(line)
        assert abs(values["pct"] - 100.0 * values["t"] / params.t_end) <= 0.05 + 1e-9, line


# -----------------------------------------------------------------------------
# The monitor in the generic loop
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("backend", [FIXED_STEP, ADAPTIVE_WHILE, ADAPTIVE_CHECKPOINTED],
                         ids=["fixed", "while", "checkpointed"])
@pytest.mark.parametrize("interval", [1, 3])
def test_integrate_calls_the_monitor(backend, interval):
    calls = []

    def monitor(t, state):
        jax.debug.callback(lambda t, state: calls.append((float(t), float(state))), t, state)

    def step(t, state, snapshot_index, step_index):
        return jnp.asarray(0.125, jnp.float32), state + 1.0

    t, state, _, num_iterations = jax.jit(lambda s: integrate(
        s, step, 1.0, backend=backend, num_steps=8, num_checkpoints=4,
        t_start=jnp.float32(0.0), monitor=monitor, monitor_interval=interval,
    ))(jnp.float32(0.0))
    jax.effects_barrier()
    assert int(num_iterations) == 8 and float(state) == 8.0
    # after steps interval, 2 interval, ...: the clock and the state after that step
    assert sorted(calls) == [(0.125 * k, float(k)) for k in range(interval, 9, interval)]


# -----------------------------------------------------------------------------
# Runs on one device and split over four
# -----------------------------------------------------------------------------


def _fd_hydro():
    num_cells = 16
    boundary = BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY)
    config = SimulationConfig(
        solver_mode=FINITE_DIFFERENCE, backend_config=_NATIVE, dimensionality=3, num_cells=num_cells,
        boundary_settings=BoundarySettings(boundary, boundary, boundary),
    )
    registered_variables = get_registered_variables(config)
    centres = (jnp.arange(num_cells) + 0.5) / num_cells
    x, y, z = jnp.meshgrid(centres, centres, centres, indexing="ij")
    two_pi = 2.0 * jnp.pi
    state = construct_primitive_state(
        config, registered_variables,
        density=1.0 + 0.3 * jnp.sin(two_pi * x) * jnp.cos(two_pi * y) + 0.1 * jnp.cos(two_pi * z) + 0.05 * x,
        velocity_x=0.4 * jnp.sin(two_pi * y) * jnp.cos(two_pi * z),
        velocity_y=0.3 * jnp.cos(two_pi * x) + 0.1 * jnp.sin(two_pi * z),
        velocity_z=0.2 * jnp.sin(two_pi * (x + y)),
        gas_pressure=1.0 + 0.2 * jnp.cos(two_pi * x) * jnp.sin(two_pi * z),
    )
    return config, SimulationParams(t_end=0.02, C_cfl=0.8), registered_variables, state


def _fd_mhd():
    num_cells = 16
    periodic = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)
    config = SimulationConfig(
        solver_mode=FINITE_DIFFERENCE, backend_config=_NATIVE, dimensionality=3, num_cells=num_cells, mhd=True,
        boundary_settings=BoundarySettings(periodic, periodic, periodic),
    )
    registered_variables = get_registered_variables(config)
    centres = (jnp.arange(num_cells) + 0.5) / num_cells
    x, y, z = jnp.meshgrid(centres, centres, centres, indexing="ij")
    two_pi = 2.0 * jnp.pi
    b_0 = 1.0 / jnp.sqrt(4.0 * jnp.pi)
    state = construct_primitive_state(
        config, registered_variables,
        density=jnp.full_like(x, 25.0 / (36.0 * jnp.pi)) * (1.0 + 0.1 * jnp.sin(two_pi * z) + 0.02 * x),
        velocity_x=-jnp.sin(two_pi * y),
        velocity_y=jnp.sin(two_pi * x),
        velocity_z=0.1 * jnp.sin(two_pi * x),
        magnetic_field_x=-b_0 * jnp.sin(two_pi * y),
        magnetic_field_y=b_0 * jnp.sin(2.0 * two_pi * x),
        magnetic_field_z=jnp.full_like(x, 0.1 * b_0),
        gas_pressure=jnp.full_like(x, 5.0 / (12.0 * jnp.pi)),
    )
    return config, SimulationParams(t_end=0.01, C_cfl=0.4), registered_variables, state


def _vl2_hydro():
    num_cells = 12
    open_axis = BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY)
    config = SimulationConfig(
        dimensionality=3, num_cells=num_cells, solver_mode=FINITE_VOLUME,
        solver_config=FVSolverConfig(time_integrator=VL2), backend_config=_NATIVE,
        boundary_settings=BoundarySettings(open_axis, open_axis, open_axis),
    )
    registered_variables = get_registered_variables(config)
    centres = (jnp.arange(num_cells) + 0.5) / num_cells - 0.5
    x, y, z = jnp.meshgrid(centres, centres, centres, indexing="ij")
    radius = jnp.sqrt((x - 0.04) ** 2 + (y + 0.02) ** 2 + z**2)
    state = construct_primitive_state(
        config, registered_variables,
        density=1.0 + 0.2 * jnp.exp(-(radius / 0.2) ** 2),
        velocity_x=0.1 * jnp.sin(2.0 * jnp.pi * y),
        velocity_y=jnp.zeros_like(x),
        velocity_z=jnp.zeros_like(x),
        gas_pressure=jnp.where(radius < 0.2, 10.0, 0.1),
    )
    return config, SimulationParams(t_end=0.03, C_cfl=0.4), registered_variables, state


SETUPS = {"fd_hydro": _fd_hydro, "fd_mhd": _fd_mhd, "vl2_hydro": _vl2_hydro}


def _sharding():
    """The state split over four CPU devices, two along x and two along y."""
    mesh = jax.make_mesh((1, 2, 2, 1), ("variable", "x", "y", "z"), axis_types=(AxisType.Auto,) * 4,
                         devices=jax.devices()[:4])
    return NamedSharding(mesh, PartitionSpec("variable", "x", "y", "z"))


class _Recorder:
    """Takes the place of the host printer and keeps the values of every line."""

    def __init__(self):
        self.lines = []

    def __call__(self, t, *args, **kwargs):
        positional = ("min_density", "min_pressure", "max_speed", "max_temperature", "has_nan", "max_density",
                      "max_density_index", "fraction")
        values = dict(t=np.asarray(t), **{n: np.asarray(v) for n, v in zip(positional, args)})
        values.update({n: np.asarray(v) for n, v in kwargs.items() if v is not None})
        self.lines.append(values)


def _run(setup, monitor, sharding, monkeypatch):
    config, params, registered_variables, state = SETUPS[setup]()
    config = finalize_config(config._replace(monitor_diagnostics=monitor), state.shape)
    recorder = _Recorder()
    monkeypatch.setattr(_diagnostics_monitor, "_show_diagnostics", recorder)
    if sharding is not None:
        state = jax.device_put(state, sharding)
    final = time_integration(state, config, params, registered_variables, sharding=sharding)
    final = np.asarray(final)
    jax.effects_barrier()
    return final, recorder.lines


#: PROVISIONAL (gpu.json pending). Off the CPU: the run with the monitor against the run without it.
MONITOR_TOLERANCE = 1e-6


@pytest.mark.devices(4)
@pytest.mark.parametrize("setup", list(SETUPS))
def test_monitor_on_one_and_four_devices(setup, monkeypatch):
    results = {}
    for split in (False, True):
        sharding = _sharding() if split else None
        off, no_lines = _run(setup, False, sharding, monkeypatch)
        on, lines = _run(setup, True, sharding, monkeypatch)
        assert no_lines == []
        assert np.all(np.isfinite(on))
        assert_bitwise_on_cpu(
            on, off, MONITOR_TOLERANCE * largest_per_variable(off), f"{setup}: the run with the monitor"
        )
        results[split] = lines

    one, four = results[False], results[True]
    assert len(one) == len(four) >= 3
    expected_fields = {"t", "min_density", "min_pressure", "max_speed", "max_temperature", "has_nan", "max_density",
                       "max_density_index", "total_mass"}
    if setup == "fd_mhd":
        expected_fields |= {"max_magnetic_field", "min_plasma_beta", "relative_divergence"}
    for line_one, line_four in zip(one, four):
        assert set(line_one) == set(line_four) == expected_fields
        assert not line_one["has_nan"] and not line_four["has_nan"]
        np.testing.assert_array_equal(line_four["max_density_index"], line_one["max_density_index"])
        for name in expected_fields - {"has_nan", "max_density_index"}:
            # the divergence error of a divergence-free field is rounding noise itself
            atol = 1e-6 if name == "relative_divergence" else 0.0
            # a float32 sum over the grid in another order
            rtol = 1e-5 if name == "total_mass" else 2e-6
            np.testing.assert_allclose(line_four[name], line_one[name], rtol=rtol, atol=atol, err_msg=name)


# -----------------------------------------------------------------------------
# The compiled four-device program
# -----------------------------------------------------------------------------

_COLLECTIVE = re.compile(
    r"= (\S+) (all-to-all|all-reduce|collective-permute|all-gather|reduce-scatter)(?:-start)?\("
)


def _collectives(text):
    """(kind, element count) of every collective of a compiled HLO module text (a tuple shape counts its parts)."""
    found = []
    for shape, kind in _COLLECTIVE.findall(text):
        size = sum(
            int(np.prod([int(n) for n in dims.split(",") if n])) if dims else 1
            for dims in re.findall(r"\w+\[([\d,]*)\]", shape)
        )
        found.append((kind, size))
    return found


def _lowered(setup, monitor):
    """The compiled program of ``_time_integration`` on the four-device split, and its jaxpr."""
    config, params, registered_variables, state = SETUPS[setup]()
    config = finalize_config(config._replace(monitor_diagnostics=monitor), state.shape)
    sharding = _sharding()
    state = jax.device_put(state, sharding)
    helper_data = get_helper_data(
        config, sharding, padded=config.boundary_handling != PERIODIC_ROLL,
        requirements=_helper_data_requirements(config),
    )
    params = _place_params_on_mesh(params, sharding, config)
    jitted = jax.jit(time_integration_module._time_integration,
                     static_argnames=["config", "registered_variables", "snapshot_callable"])
    with sharding.mesh, pallas_mesh_context(sharding.mesh, sharding.spec, config.backend_config.halo_exchange):
        text = jitted.lower(state, config, params, registered_variables, helper_data).compile().as_text()
        jaxpr = str(jax.make_jaxpr(
            lambda s: time_integration_module._time_integration(s, config, params, registered_variables, helper_data)
        )(state))
    # the cells of one cell layer of a shard of the padded state (its largest face)
    local = [(n + 2 * config.num_ghost_cells) // split for n, split in zip(state.shape[1:], (2, 2, 1))]
    layer = max(int(np.prod(local)) // n for n in local)
    return text, jaxpr, layer


@pytest.mark.devices(4)
@pytest.mark.parametrize("setup", list(SETUPS))
def test_monitor_adds_only_scalar_collectives(setup):
    text_off, jaxpr_off, _ = _lowered(setup, False)
    text_on, jaxpr_on, layer = _lowered(setup, True)
    off, on = Counter(_collectives(text_off)), Counter(_collectives(text_on))
    added = on - off
    assert off - on == Counter()  # the step itself is partitioned as before
    assert added, "the reductions of the monitor are collectives on the split state"
    for kind, size in added:
        if kind == "collective-permute":
            # the halo of the sixth-order divergence stencil of MHD: at most three cell layers of a shard
            assert setup == "fd_mhd" and size <= 3 * layer, (kind, size, layer)
        else:
            assert kind == "all-reduce" and size <= 8, (kind, size)
    whole = [(kind, size) for kind, size in on.elements() if kind in ("all-gather", "all-to-all")]
    assert whole == [(kind, size) for kind, size in off.elements() if kind in ("all-gather", "all-to-all")]
    assert jaxpr_on.count("argmax") == jaxpr_off.count("argmax")
    assert jaxpr_on.count("argmin") == jaxpr_off.count("argmin")
    assert jaxpr_on.count("debug_callback") > jaxpr_off.count("debug_callback")


def test_monitor_has_no_argmax():
    config = _hydro_config()
    registered_variables = get_registered_variables(config)
    state = jnp.asarray(_padded_state(registered_variables, (10, 9, 8)))
    monitor = build_diagnostics_monitor(config, SimulationParams(), registered_variables)
    loop_state = time_integration_module.LoopState(state)
    jaxpr = str(jax.make_jaxpr(monitor)(jnp.float32(0.1), loop_state))
    assert "argmax" not in jaxpr and "argmin" not in jaxpr
    assert "debug_callback" in jaxpr
