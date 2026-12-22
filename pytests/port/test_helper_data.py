"""
The helper data on the port (``port/PORT_SPEC.md`` D8, items F8 and F9; task C4c).

* Requirements (F9): a configuration without the fork's modules requests exactly what upstream ``4e18d3a`` requests;
  each fork module switches on exactly its fields (``r`` for the CGOLS central wind, the three 1D cell-centre axes
  for the CGOLS clusters and smooth disk, the FUV point-source heating of the cooling and the per-cell radiation
  field of the chemistry).
* Sharded build (F8): with a sharding, ``get_helper_data`` builds the fields in a jit with ``out_shardings``. The
  result equals the eager build (no sharding): bit for bit for the 1D axes and the centres, to 8 ulp for ``r``
  (measured: at most 1 ulp), padded and unpadded, in float32 and float64, for several mesh layouts; every field
  carries the sharding of the state's spatial axes (3D fields) or is replicated (1D axes).
* With only ``r`` requested, the build forms no ``(X, Y, Z, 3)`` coordinate array: the lowered program has no such
  tensor and the compiled program needs no temporary buffer of a field's size.
* ``r`` built alone equals ``r`` built from the meshgrid bit for bit and the analytic distance to the box centre on
  the padded grid.
* Inside an outer ``jax.jit`` (the helper data built while tracing) the sharded build works, keeps its shardings and
  gives the eager values to rounding; so does ``time_integration`` with a sharding.
* Upstream's stellar wind (the module that reads ``r`` and ``geometric_centers``) gives the final states stored by
  ``make_golden_helper_data.py`` from the code before this task, plain and inside an outer ``jax.jit``: to rounding
  everywhere, bit for bit for the cases that do not depend on the CPU thread count (with more than four cores).

The two-process build is tested in ``pytests/parallel/test_helper_data_two_processes.py``.

    JAX_PLATFORMS=cpu python -m pytest pytests/port/test_helper_data.py
"""

# general
import os
import re
import sys

# testing
import pytest

# jax
import jax
from jax.sharding import AxisType, NamedSharding, PartitionSpec

# numerics
import numpy as np

# astronomix constants
from astronomix import FINITE_VOLUME
from astronomix._modules._cgols_wind.cgols_wind_options import (
    CENTRAL_SPHERE,
    CLUSTER_SPHERES,
    SMOOTH_DISK,
)
from astronomix.option_classes.simulation_config import SPHERICAL

# astronomix containers
from astronomix import SimulationConfig, SnapshotSettings
from astronomix._modules._chemistry.chemistry_options import ChemistryConfig
from astronomix._modules._cgols_wind.cgols_wind_options import CGOLSWindConfig
from astronomix._modules._cooling.cooling_options import CoolingConfig
from astronomix.option_classes import WindConfig
from astronomix.option_classes.simulation_config import StaticFloatVector, StaticIntVector

# astronomix functions
from astronomix.data_classes.simulation_helper_data import (
    _ALL_FIELDS_REQUIRED,
    HelperDataRequirements,
    _helper_data_requirements,
    get_helper_data,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from _backend_rule import assert_bitwise_on_cpu  # noqa: E402
from _helper_data_wind_cases import CASES as WIND_CASES  # noqa: E402
from _helper_data_wind_cases import run_case  # noqa: E402

GOLDEN_PATH = os.path.join(_HERE, "golden", "helper_data_wind.npz")

#: Mesh axis names of the state (variable, x, y, z).
AXES = ("variable", "x", "y", "z")

#: The largest difference of ``r`` between the sharded and the eager build, in units in the last place.
MAX_ULP_R = 8

#: Off the CPU: units in the last place between ``r`` from the 1D axes and from the meshgrid (both eager builds), twice
#: the measured one. On an H200 (2026-12-22) one process gave 1 ulp in 560 of the 23040 padded float32 values; in
#: another the two agreed and the jitted build differed from them in as many, so XLA seems to compile the norm in one
#: of two ways. Harmless: a run builds one ``r``, and its users (the edge weights of the CGOLS sphere, the injection
#: mask of the stellar wind) are continuous in it and normalised by their own sum.
MAX_ULP_R_OFF_CPU = 2

AXIS_FIELDS = ("needs_cell_centers_x", "needs_cell_centers_y", "needs_cell_centers_z")


# ---------------------------------------------------------------------------------------------------------------
# requirements (F9)
# ---------------------------------------------------------------------------------------------------------------


def _requested(requirements):
    """The names of the requested fields."""
    return {name for name, value in requirements._asdict().items() if value}


#: Configurations without the fork's modules -> the fields upstream 4e18d3a requests for them.
UPSTREAM_CASES = {
    "default 1D": (SimulationConfig(), set()),
    "default 3D": (SimulationConfig(dimensionality=3), set()),
    "FV spherical 1D": (
        SimulationConfig(solver_mode=FINITE_VOLUME, geometry=SPHERICAL),
        {"needs_geometric_centers", "needs_volumetric_centers", "needs_r_hat_alpha"},
    ),
    "stellar wind 1D": (
        SimulationConfig(wind_config=WindConfig(stellar_wind=True)),
        {"needs_cell_volumes", "needs_inner_cell_boundaries", "needs_outer_cell_boundaries"},
    ),
    "stellar wind 3D": (
        SimulationConfig(dimensionality=3, wind_config=WindConfig(stellar_wind=True)),
        {
            "needs_cell_volumes",
            "needs_inner_cell_boundaries",
            "needs_outer_cell_boundaries",
            "needs_geometric_centers",
            "needs_r",
        },
    ),
    "snapshots 1D total mass": (
        SimulationConfig(return_snapshots=True, snapshot_settings=SnapshotSettings(return_total_mass=True)),
        {"needs_cell_volumes"},
    ),
    "snapshots 3D radial momentum": (
        SimulationConfig(
            dimensionality=3,
            return_snapshots=True,
            snapshot_settings=SnapshotSettings(return_radial_momentum=True),
        ),
        {"needs_geometric_centers"},
    ),
}


@pytest.mark.parametrize("name", list(UPSTREAM_CASES))
def test_requirements_without_fork_modules_are_upstreams(name):
    config, expected = UPSTREAM_CASES[name]
    assert _requested(_helper_data_requirements(config)) == expected


_BASE = SimulationConfig(dimensionality=3)

#: A fork module switched on in a 3D configuration -> the fields it adds.
FORK_CASES = {
    "CGOLS central sphere": (
        _BASE._replace(cgols_wind_config=CGOLSWindConfig(cgols_wind=True, injection_geometry=CENTRAL_SPHERE)),
        {"needs_r"},
    ),
    "CGOLS cluster spheres": (
        _BASE._replace(cgols_wind_config=CGOLSWindConfig(cgols_wind=True, injection_geometry=CLUSTER_SPHERES)),
        set(AXIS_FIELDS),
    ),
    "CGOLS smooth disk": (
        _BASE._replace(cgols_wind_config=CGOLSWindConfig(cgols_wind=True, injection_geometry=SMOOTH_DISK)),
        set(AXIS_FIELDS),
    ),
    "CGOLS geometry without the wind": (
        _BASE._replace(cgols_wind_config=CGOLSWindConfig(cgols_wind=False, injection_geometry=CLUSTER_SPHERES)),
        set(),
    ),
    "FUV point-source heating": (
        _BASE._replace(cooling_config=CoolingConfig(cooling=True, fuv_point_source_heating=True)),
        set(AXIS_FIELDS),
    ),
    "FUV point-source heating without cooling": (
        _BASE._replace(cooling_config=CoolingConfig(cooling=False, fuv_point_source_heating=True)),
        set(),
    ),
    "cooling without FUV heating": (_BASE._replace(cooling_config=CoolingConfig(cooling=True)), set()),
    "chemistry radiation field per cell": (
        _BASE._replace(chemistry_config=ChemistryConfig(chemistry=True, radiation_field_per_cell=True)),
        set(AXIS_FIELDS),
    ),
    "radiation field per cell without chemistry": (
        _BASE._replace(chemistry_config=ChemistryConfig(chemistry=False, radiation_field_per_cell=True)),
        set(),
    ),
    "chemistry without the per-cell field": (
        _BASE._replace(chemistry_config=ChemistryConfig(chemistry=True)),
        set(),
    ),
}


@pytest.mark.parametrize("name", list(FORK_CASES))
def test_each_fork_module_requests_exactly_its_fields(name):
    config, expected = FORK_CASES[name]
    assert _requested(_helper_data_requirements(config)) == expected


def test_fork_fields_add_to_upstreams():
    """The CGOLS central wind next to upstream's stellar wind adds nothing (``r`` is already requested); the
    clusters add the three axes."""
    wind = SimulationConfig(dimensionality=3, wind_config=WindConfig(stellar_wind=True))
    upstream = _requested(_helper_data_requirements(wind))
    central = wind._replace(cgols_wind_config=CGOLSWindConfig(cgols_wind=True, injection_geometry=CENTRAL_SPHERE))
    clusters = wind._replace(cgols_wind_config=CGOLSWindConfig(cgols_wind=True, injection_geometry=CLUSTER_SPHERES))
    assert _requested(_helper_data_requirements(central)) == upstream
    assert _requested(_helper_data_requirements(clusters)) == upstream | set(AXIS_FIELDS)


# ---------------------------------------------------------------------------------------------------------------
# sharded build (F8)
# ---------------------------------------------------------------------------------------------------------------

#: A 3D grid of unequal sides (box 1 x 1 x 2) with 4 ghost cells: padded 24 x 24 x 40, so every split divides it.
GRID_CONFIG = SimulationConfig(
    dimensionality=3,
    num_cells=StaticIntVector(16, 16, 32),
    box_size=StaticFloatVector(1.0, 1.0, 2.0),
    num_ghost_cells=4,
)

#: name -> (mesh layout over (variable, x, y, z), PartitionSpec of the state)
LAYOUTS = {
    "1x4x1x1": ((1, 4, 1, 1), PartitionSpec(*AXES)),
    "1x2x2x1": ((1, 2, 2, 1), PartitionSpec(*AXES)),
    # z split: every spatial entry of the spec is used
    "1x1x2x2": ((1, 1, 2, 2), PartitionSpec(*AXES)),
    # a mesh axis on the variables: the fields are replicated over it
    "2x1x2x1": ((2, 1, 2, 1), PartitionSpec(*AXES)),
    # a spec shorter than the state's rank (y and z not named)
    "1x4x1x1 short spec": ((1, 4, 1, 1), PartitionSpec(None, "x")),
}

REQUIREMENT_SETS = {
    "all fields": _ALL_FIELDS_REQUIRED,
    "r only": HelperDataRequirements(needs_r=True),
    "axes only": HelperDataRequirements(needs_cell_centers_x=True, needs_cell_centers_y=True, needs_cell_centers_z=True),
}


def _state_sharding(layout, spec):
    devices = jax.devices()[: int(np.prod(layout))]
    mesh = jax.make_mesh(layout, AXES, axis_types=(AxisType.Auto,) * 4, devices=devices)
    return NamedSharding(mesh, spec)


def _spatial_spec(spec):
    """The spatial entries of a state spec, padded to three."""
    entries = tuple(spec[1:4])
    return entries + (None,) * (3 - len(entries))


def _ulp_difference(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    return float(np.max(np.abs(a - b) / np.spacing(np.abs(b))))


@pytest.mark.devices(4)
@pytest.mark.parametrize("double_precision", [False, True], ids=["float32", "float64"])
@pytest.mark.parametrize("padded", [False, True], ids=["unpadded", "padded"])
@pytest.mark.parametrize("layout_name", list(LAYOUTS))
@pytest.mark.parametrize("requirements_name", list(REQUIREMENT_SETS))
def test_sharded_build_equals_eager_build(requirements_name, layout_name, padded, double_precision):
    requirements = REQUIREMENT_SETS[requirements_name]
    layout, spec = LAYOUTS[layout_name]
    sharding = _state_sharding(layout, spec)
    with jax.enable_x64(double_precision):
        eager = get_helper_data(GRID_CONFIG, padded=padded, requirements=requirements)
        sharded = get_helper_data(GRID_CONFIG, sharding, padded=padded, requirements=requirements)

    ngc = GRID_CONFIG.num_ghost_cells if padded else 0
    grid_shape = tuple(n + 2 * ngc for n in (16, 16, 32))
    spatial = _spatial_spec(spec)
    expected_dtype = np.float64 if double_precision else np.float32
    names = [name for name, value in eager._asdict().items() if value is not None]
    assert names == [name for name, value in sharded._asdict().items() if value is not None]
    assert names, "nothing built"
    for name in names:
        built = getattr(sharded, name)
        reference = getattr(eager, name)
        assert built.shape == reference.shape, name
        assert built.dtype == expected_dtype, name
        if name == "r":
            assert built.shape == grid_shape
            assert _ulp_difference(built, reference) <= MAX_ULP_R
            expected_sharding = NamedSharding(sharding.mesh, PartitionSpec(*spatial))
        else:
            np.testing.assert_array_equal(np.asarray(built), np.asarray(reference), err_msg=name)
            if name in ("geometric_centers", "volumetric_centers"):
                assert built.shape == grid_shape + (3,)
                expected_sharding = NamedSharding(sharding.mesh, PartitionSpec(*spatial, None))
            else:
                expected_sharding = NamedSharding(sharding.mesh, PartitionSpec())
        assert built.sharding.is_equivalent_to(expected_sharding, built.ndim), (name, built.sharding)
    if sharded.geometric_centers is not None and sharded.volumetric_centers is not None:
        # one array for both centre fields, as in the eager Cartesian build
        assert sharded.volumetric_centers is sharded.geometric_centers


@pytest.mark.devices(4)
@pytest.mark.parametrize(
    "config",
    [
        SimulationConfig(dimensionality=1, num_cells=32, num_ghost_cells=2),
        SimulationConfig(dimensionality=1, num_cells=32, num_ghost_cells=2, geometry=SPHERICAL),
        SimulationConfig(
            dimensionality=2,
            num_cells=StaticIntVector(16, 32, 1),
            box_size=StaticFloatVector(1.0, 2.0, 1.0),
            num_ghost_cells=2,
        ),
    ],
    ids=["1D Cartesian", "1D spherical", "2D Cartesian"],
)
def test_sharded_build_of_small_fields_is_replicated_and_exact(config):
    """Outside 3D Cartesian every field is replicated over the mesh and equals the eager build bit for bit."""
    sharding = _state_sharding((1, 4, 1, 1), PartitionSpec(*AXES))
    eager = get_helper_data(config, padded=True)
    sharded = get_helper_data(config, sharding, padded=True)
    replicated = NamedSharding(sharding.mesh, PartitionSpec())
    for name, reference in eager._asdict().items():
        built = getattr(sharded, name)
        if reference is None:
            assert built is None, name
            continue
        np.testing.assert_array_equal(np.asarray(built), np.asarray(reference), err_msg=name)
        assert built.sharding.is_equivalent_to(replicated, built.ndim), name


@pytest.mark.devices(4)
@pytest.mark.parametrize("double_precision", [False, True], ids=["float32", "float64"])
@pytest.mark.parametrize("layout_name", ["1x4x1x1", "1x2x2x1"])
@pytest.mark.parametrize("requirements_name", list(REQUIREMENT_SETS))
def test_sharded_build_inside_an_outer_jit(requirements_name, layout_name, double_precision):
    """``get_helper_data`` with a sharding, called while an outer ``jax.jit`` traces (as ``time_integration`` is
    when a user jits it): the eagerly built 1D axes are tracers there and stay inside the program. The 3D fields keep
    the state's spatial sharding. Traced, ``jnp.linspace`` and the arithmetic round differently from the eager calls
    (upstream's build under a jit does the same; measured up to 4 ulp on the axes, 15 ulp on ``r`` near the box
    centre), so the values are compared with the eager build to an absolute tolerance of 4 ulp of the largest
    coordinate."""
    requirements = REQUIREMENT_SETS[requirements_name]
    layout, spec = LAYOUTS[layout_name]
    sharding = _state_sharding(layout, spec)
    with jax.enable_x64(double_precision):
        eager = get_helper_data(GRID_CONFIG, padded=True, requirements=requirements)
        traced = jax.jit(lambda: get_helper_data(GRID_CONFIG, sharding, padded=True, requirements=requirements))()
    epsilon = np.finfo(np.float64 if double_precision else np.float32).eps
    tolerance = 4 * epsilon * (2.0 + 2 * GRID_CONFIG.num_ghost_cells / 16)
    spatial = _spatial_spec(spec)
    for name, reference in eager._asdict().items():
        built = getattr(traced, name)
        if reference is None:
            assert built is None, name
            continue
        assert built.shape == reference.shape, name
        assert built.dtype == reference.dtype, name
        np.testing.assert_allclose(np.asarray(built), np.asarray(reference), rtol=0.0, atol=tolerance, err_msg=name)
        if name == "r":
            expected = NamedSharding(sharding.mesh, PartitionSpec(*spatial))
            assert built.sharding.is_equivalent_to(expected, built.ndim), built.sharding
        elif name in ("geometric_centers", "volumetric_centers"):
            expected = NamedSharding(sharding.mesh, PartitionSpec(*spatial, None))
            assert built.sharding.is_equivalent_to(expected, built.ndim), (name, built.sharding)


@pytest.mark.devices(4)
def test_time_integration_with_a_sharding_inside_an_outer_jit():
    """A default 3D run with a sharding, ``time_integration`` wrapped in ``jax.jit`` (upstream runs this): it works
    and equals the plain call to rounding."""
    from astronomix import (
        NATIVE_JAX,
        BackendConfig,
        SimulationParams,
        finalize_config,
        get_registered_variables,
        time_integration,
    )

    sharding = _state_sharding((1, 4, 1, 1), PartitionSpec(*AXES))
    config = SimulationConfig(
        dimensionality=3, num_cells=16, backend_config=BackendConfig(backend=NATIVE_JAX), progress_bar=False
    )
    registered_variables = get_registered_variables(config)
    state = np.zeros((registered_variables.num_vars, 16, 16, 16), np.float32)
    state[registered_variables.density_index] = 1.0 + 0.1 * np.sin(2 * np.pi * (np.arange(16) + 0.5) / 16)[:, None, None]
    state[registered_variables.pressure_index] = 1.0
    state = jax.device_put(state, sharding)
    config = finalize_config(config, state.shape)
    params = SimulationParams(t_end=0.01)

    def integrate(state):
        return time_integration(state, config, params, registered_variables, sharding=sharding)

    plain = np.asarray(integrate(state))
    traced = np.asarray(jax.jit(integrate)(state))
    assert np.all(np.isfinite(traced))
    np.testing.assert_allclose(traced, plain, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("double_precision", [False, True], ids=["float32", "float64"])
@pytest.mark.parametrize("padded", [False, True], ids=["unpadded", "padded"])
def test_r_alone_equals_meshgrid_r_and_the_distance_to_the_box_centre(padded, double_precision):
    """``r`` built alone (from the 1D axes) equals ``r`` built with the centres (from the meshgrid) bit for bit on
    the CPU (elsewhere to ``MAX_ULP_R_OFF_CPU``), and the analytic distance of the cell centres (ghost cells included) to the box centre to rounding."""
    with jax.enable_x64(double_precision):
        alone = np.asarray(get_helper_data(GRID_CONFIG, padded=padded, requirements=HelperDataRequirements(needs_r=True)).r)
        with_centres = np.asarray(get_helper_data(GRID_CONFIG, padded=padded).r)
    ulp = np.spacing(np.abs(with_centres))
    assert_bitwise_on_cpu(alone, with_centres, MAX_ULP_R_OFF_CPU * ulp, "r from the axes against the meshgrid")

    ngc = GRID_CONFIG.num_ghost_cells if padded else 0
    spacing = 1.0 / 16
    offsets = [
        (np.arange(-ngc, cells + ngc) + 0.5) * spacing - length / 2
        for cells, length in zip((16, 16, 32), (1.0, 1.0, 2.0))
    ]
    analytic = np.sqrt(
        offsets[0][:, None, None] ** 2 + offsets[1][None, :, None] ** 2 + offsets[2][None, None, :] ** 2
    )
    assert alone.shape == analytic.shape == tuple(n + 2 * ngc for n in (16, 16, 32))
    # The cell centres come from upstream's jnp.linspace, whose values are off by a few ulp of the largest
    # coordinate (e.g. 0.96875006 for 0.96875 in float32, padded); near the box centre that is a relative error of
    # ~1e-6 in r. So the tolerance is absolute, in units of the largest coordinate.
    epsilon = np.finfo(np.float64 if double_precision else np.float32).eps
    tolerance = 4 * epsilon * (2.0 + 2 * ngc * spacing)
    # the smallest distance is half a cell diagonal of the eight central cells
    np.testing.assert_allclose(alone.min(), np.sqrt(3) * spacing / 2, rtol=0.0, atol=tolerance)
    np.testing.assert_allclose(alone, analytic, rtol=0.0, atol=tolerance)


@pytest.mark.devices(4)
@pytest.mark.parametrize("requirements_name", ["r only", "r and centres"])
def test_r_alone_forms_no_coordinate_field(monkeypatch, requirements_name):
    """With only ``r`` requested, the jitted build has no ``(X, Y, Z, 3)`` tensor and no temporary buffer of a
    field's size; with the centres requested as well both appear (the control)."""
    requirements = HelperDataRequirements(needs_r=True, needs_geometric_centers=requirements_name != "r only")
    sharding = _state_sharding((1, 2, 2, 1), PartitionSpec(*AXES))

    lowered = []
    real_jit = jax.jit

    def recording_jit(function, **options):
        jitted = real_jit(function, **options)

        def call(*arguments):
            lowered.append(jitted.lower(*arguments))
            return jitted(*arguments)

        return call

    monkeypatch.setattr(jax, "jit", recording_jit)
    helper_data = get_helper_data(GRID_CONFIG, sharding, padded=True, requirements=requirements)
    monkeypatch.undo()

    assert len(lowered) == 1
    assert helper_data.r.shape == (24, 24, 40)
    text = lowered[0].as_text()
    has_coordinate_tensor = re.search(r"tensor<24x24x40x3xf(32|64)>", text) is not None
    memory = lowered[0].compile().memory_analysis()
    shard_bytes = 12 * 12 * 40 * helper_data.r.dtype.itemsize
    # every device computes only its shard of r
    assert memory.output_size_in_bytes >= shard_bytes
    if requirements_name == "r only":
        assert not has_coordinate_tensor
        assert memory.output_size_in_bytes < 2 * shard_bytes
        assert memory.temp_size_in_bytes < shard_bytes
    else:
        assert has_coordinate_tensor


# ---------------------------------------------------------------------------------------------------------------
# a run with upstream's stellar wind
# ---------------------------------------------------------------------------------------------------------------


#: The cases whose final state does not depend on the number of CPU threads XLA uses, as long as there are more cores
#: than the four devices (checked under ``taskset -c`` with 5, 6, 8, 12, 16 and 32 cores): only these are compared bit
#: for bit. ``open_one_device`` differs in 2 of 20480 values by 3.5e-18 between thread counts (the code before this
#: task does the same). With 2 to 4 cores XLA:CPU splits the loops of the mesh runs differently, and the ``open_mesh``
#: cases differ in 5 % of the values by at most 2.2e-16 (values of order one): there ``FEW_CORES_ATOL`` applies.
THREAD_COUNT_INDEPENDENT = {
    "periodic_one_device",
    "periodic_mesh_1x4x1x1",
    "open_mesh_1x4x1x1",
    "open_mesh_1x2x2x1",
}
NUM_DEVICES = 4
FEW_CORES_ATOL = 1e-15

WIND_RUNS = [(name, False) for name in WIND_CASES] + [
    (name, True) for name, (_, layout) in WIND_CASES.items() if layout is not None
]


@pytest.mark.devices(4)
@pytest.mark.parametrize(
    "name, outer_jit", WIND_RUNS, ids=[name + ("-outer_jit" if outer else "") for name, outer in WIND_RUNS]
)
def test_stellar_wind_run_unchanged(name, outer_jit):
    """The final state equals the one stored from the code before this task (also with ``time_integration`` inside
    an outer ``jax.jit``, where the helper data is built while tracing): to rounding (rtol 1e-12) everywhere, bit for
    bit on the CPU for the cases that do not depend on the thread count (with more cores than devices)."""
    key = f"{name}/outer_jit" if outer_jit else name
    with np.load(GOLDEN_PATH) as golden:
        reference = golden[key]
    with jax.enable_x64(True):
        final = run_case(name, outer_jit=outer_jit)
    assert final.shape == reference.shape
    # one H200 (2026-12-22), the cases on one device: 1.5e-15 absolute; the meshes have not run on GPUs yet
    np.testing.assert_allclose(final, reference, rtol=1e-12, atol=1e-14)
    if name in THREAD_COUNT_INDEPENDENT and jax.default_backend() == "cpu":
        if len(os.sched_getaffinity(0)) > NUM_DEVICES:
            np.testing.assert_array_equal(final, reference)
        else:
            np.testing.assert_allclose(final, reference, rtol=0.0, atol=FEW_CORES_ATOL)
