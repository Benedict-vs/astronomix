"""
The gas columns of the FUV field hold the cells of the box only (``port/PORT_SPEC.md`` D4): the field that heats the gas
of model B (KI02 cooling, no chemistry) does not depend on the number of ghost layers. The fork's main summed the ghost
cells too, which on open boundaries counts the edge cell of a column once more per layer and side. The chemistry has the
same rule (``test_chemistry_ghost_cells.py::test_radiation_columns_hold_the_box_only``).

Main's rule is put back here with ``revert_fuv_column`` of ``port/e2e`` (the function the old-vs-new harness uses): it
replaces the column function of the library in this process. No configuration and no switch of the driver leads to it.

* ``test_equals_main_with_mains_column``: with main's column the operator-split cooling of a step, on the state of
  ``cooling_main.npz`` read as a grid with two ghost layers, gives the fork's pressures bit for bit in every model-B
  case. So the column is the only thing that differs from main. With the port's column the cases with a gas column
  (disk term, slab) differ and the others are still main's.
* ``test_field_does_not_depend_on_the_ghost_layers``: the field the cooling is given, with the four ghost layers of the
  hydrodynamics and the twelve of MHD and with eight more, cooling after the evolve and in the stages, is that of the
  box without ghost cells. With main's column it is too high, three times as much with twelve layers as with four.
* ``test_field_with_mhd_equals_the_field_without``: the same gas with and without a magnetic field.
* ``test_run_does_not_depend_on_the_ghost_layers``: whole runs (finite differences with the operator split, VL2 with the
  cooling in the stages) on a grid with more ghost layers.
* ``test_periodic_box_is_unchanged``, ``test_without_fuv_heating_nothing_changes``: without ghost cells the result (to
  rounding), and without FUV heating the traced program, are the ones of main's column.
* ``test_a_column_needs_the_number_of_ghost_cells``: a caller that does not give the number of ghost cells is refused
  where a column enters, and only there.
* ``test_on_four_devices``: equal to one device, and the compiled cooling communicates as with main's column.
* ``test_fixed_order_sum``, ``test_no_reduction_in_the_program``: the columns are summed in an order that the program
  fixes, without a reduction, for which XLA picks one of two orders per process on a GPU (PORT_SPEC D14); also on a mesh
  split along z, where nothing is gathered.
* ``test_two_processes_agree`` (GPU): two fresh processes give the same bytes, with XLA's default options.
* ``test_driver_against_mains_column``: on the initial state of ``cgols.py`` main's field is never lower, the excess is
  confined to the columns outside the disk and has the size that the review of the chemistry's column measured.

    JAX_PLATFORMS=cpu python -m pytest -m "" pytests/port/test_fuv_gas_column.py
"""

# general
import hashlib
import json
import os
import re
import subprocess
import sys

# testing
import pytest

# jax
import jax
import jax.numpy as jnp

from jax.sharding import NamedSharding, PartitionSpec

# numerics
import numpy as np

# astronomix constants
from astronomix import (
    FINITE_DIFFERENCE,
    FINITE_VOLUME,
    LSRK4,
    NATIVE_JAX,
    OPEN_BOUNDARY,
    PERIODIC_BOUNDARY,
    VL2,
)
from astronomix._modules._cooling.cooling_options import (
    COOLING_IN_RK_STAGES,
    COOLING_OPERATOR_SPLIT,
    FUV_ATTENUATION_LINE_OF_SIGHT,
    FUV_ATTENUATION_LOCAL_JEANS,
    FUV_ATTENUATION_NONE,
    FUV_ATTENUATION_SLAB,
)
from astronomix.option_classes.simulation_config import GHOST_CELLS

# astronomix containers
from astronomix import (
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    FDSolverConfig,
    FVSolverConfig,
    SimulationConfig,
    SimulationParams,
)
from astronomix._modules._cooling.cooling_options import CoolingConfig
from astronomix.option_classes.simulation_config import StaticFloatVector, StaticIntVector
from astronomix.data_classes.simulation_helper_data import HelperData

# astronomix functions
from astronomix import (
    construct_primitive_state,
    finalize_config,
    get_registered_variables,
    time_integration,
)
from astronomix._modules._cooling import _cooling as cooling
from astronomix._modules._explicit_sources import _conserved_from_primitive, explicit_sources
from astronomix._modules._post_step_updates import post_step_updates

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _cooling_cases as cases  # noqa: E402
from test_cgols_shear_switch import _import_driver  # noqa: E402
from test_cooling_port import (  # noqa: E402
    COMPOSITION_TOLERANCE,
    DTYPES,
    GOLDEN_MAIN,
    _assert_golden,
    _helper_data,
    _kind,
    _largest_relative_difference,
    _MODEL_B_PARAMETERS,
    _precision,
    _sharding,
    mains_column,  # noqa: F401 (a fixture)
    time_integration_module,
)

pytestmark = pytest.mark.x64

#: The ghost layers ``finalize_config`` sets for the finite differences of CGOLS (dual energy, positivity-preserving
#: WENO) in 3D; the fork's main has four in both.
HYDRO_LAYERS, MHD_LAYERS = 4, 12

#: Cells of the open box, the step and the time of the cooling.
SHAPE = (8, 8, 16)
DT, TIME = 2e-4, 0.7


def _model_b(solver="fd", mhd=False, attenuation=FUV_ATTENUATION_LINE_OF_SIGHT, placement=COOLING_OPERATOR_SPLIT,
             boundary=OPEN_BOUNDARY, layers=None, shape=SHAPE, **options):
    """A model-B box (dx = 10 kpc / 64) around the starburst: densities that fall from the midplane of the box to a
    tenth at its ends in z, times a random factor (surface densities of 20 to 60 Msun / pc^2, optical depths of order
    1), temperatures 300 .. 10^6 times the floor, velocities up to 50 km/s, a starburst of a hundredth of model B's (so
    that the disk term counts, as in the outer disk of model B), with ``mhd`` a uniform field; the numerics of CGOLS
    (LSRK4, positivity-preserving WENO, dual energy) or VL2.
    ``layers`` ghost layers instead of those of ``finalize_config``.

    Returns:
        The primitive state, the finalized configuration, the parameters, the registered variables.
    """
    if solver == "fd":
        # the cooling in the stages does not go with the dual energy
        scheme = dict(solver_mode=FINITE_DIFFERENCE, solver_config=FDSolverConfig(
            time_integrator=LSRK4, weno_positivity_preserving=True, dual_energy=placement == COOLING_OPERATOR_SPLIT,
        ))  # fmt: skip
    else:
        scheme = dict(solver_mode=FINITE_VOLUME, solver_config=FVSolverConfig(time_integrator=VL2))
    axis = BoundarySettings1D(boundary, boundary)
    extent = [n * cases.GRID_SPACING for n in shape]
    settings = dict(
        dimensionality=3, num_cells=StaticIntVector(*shape), box_size=StaticFloatVector(*extent), mhd=mhd,
        backend_config=BackendConfig(backend=NATIVE_JAX), boundary_settings=BoundarySettings(axis, axis, axis),
        progress_bar=False, fixed_timestep=True, num_timesteps=2,
        cooling_config=cases.model_b_cooling_config(fuv_attenuation=attenuation, cooling_placement=placement),
        **scheme,
    )  # fmt: skip
    config = SimulationConfig(**{**settings, **options})
    registered_variables = get_registered_variables(config)
    cooling_params = cases.model_b_cooling_params()
    source = cooling_params.fuv_source_params
    cooling_params = cooling_params._replace(fuv_source_params=source._replace(
        source_positions=0.5 * jnp.array([extent]), luminosity_values=0.01 * source.luminosity_values
    ))  # fmt: skip
    rng = np.random.default_rng(3)
    height = np.abs(np.linspace(-1.0, 1.0, shape[2]))
    density = jnp.asarray(30.0 * 10.0 ** (rng.uniform(-0.3, 0.3, shape) - height))
    temperature = jnp.asarray(cooling_params.floor_temperature * 10.0 ** rng.uniform(2.5, 6.0, shape))
    fields = dict(
        density=density,
        gas_pressure=cooling.get_pressure_from_temperature(
            density, temperature, cooling_params.hydrogen_mass_fraction, cooling_params.metal_mass_fraction
        ),
        **{f"velocity_{name}": jnp.asarray(rng.uniform(-0.5, 0.5, shape)) for name in "xyz"},
    )
    if mhd:
        for name in "xyz":
            fields[f"magnetic_field_{name}"] = fields[f"interface_magnetic_field_{name}"] = jnp.full(shape, 0.1)
    state = construct_primitive_state(config=config, registered_variables=registered_variables, **fields)
    config = finalize_config(config, state.shape)
    if layers is not None:
        config = config._replace(num_ghost_cells=layers)
    params = SimulationParams(
        t_end=2 * DT, C_cfl=0.4, gamma=cases.GAMMA, minimum_density=1e-6, minimum_pressure=1e-10,
        cooling_params=cooling_params, step_start_time=TIME,
    )  # fmt: skip
    return state, config, params, registered_variables


def _pad(state, config, params, registered_variables):
    return time_integration_module._prepare_padded_state(state, config, params, registered_variables)


class _ArgumentsRecorded(Exception):
    """Carries the arguments of the FUV field out of a cooling update."""


def _field_of_the_cooling(monkeypatch, state, config, params, registered_variables):
    """The FUV field that the cooling of a step is given on the (padded) grid of a run, in the cells of the box.
    The cooling stops at the call of the field, which is then evaluated with the arguments it was given."""

    def recording(*arguments):
        raise _ArgumentsRecorded(*arguments)

    padded = _pad(state, config, params, registered_variables)
    helper_data = _helper_data(config)
    with monkeypatch.context() as patch, jax.disable_jit(), pytest.raises(_ArgumentsRecorded) as recorded:
        patch.setattr(cooling, "fuv_radiation_field", recording)
        if config.cooling_config.cooling_placement == COOLING_OPERATOR_SPLIT:
            post_step_updates(padded, DT, config, params, helper_data, registered_variables, TIME)
        else:
            conserved = _conserved_from_primitive(padded, params.gamma, config, registered_variables)
            explicit_sources(
                conserved, DT, params.gamma, config, params, helper_data, registered_variables,
                primitive_state=padded,
            )  # fmt: skip
    # static: the attenuation, the disk term and the number of ghost cells
    field = jax.jit(cooling.fuv_radiation_field, static_argnums=(3, 4, 7))(*recorded.value.args)
    layers = config.num_ghost_cells
    return np.asarray(field[(slice(layers, -layers),) * 3] if layers else field)


# -------------------------------------------------------------
# ========================= against main ======================
# -------------------------------------------------------------

#: The model-B cases whose heating reads a gas column (the disk term or the slab attenuation).
CASES_WITH_A_COLUMN = ("b_fuv_los", "b_fuv_los_cache", "b_fuv_slab", "b_implicit", "b_tabulated")


@pytest.mark.parametrize("name, tag", _MODEL_B_PARAMETERS, ids=[f"{n}-{t}" for n, t in _MODEL_B_PARAMETERS])
def test_equals_main_with_mains_column(mains_column, name, tag):
    """The cooling as a step of a run calls it, on the golden state read as a padded grid (two ghost layers): with the
    column of the fork's main the fork's pressures bit for bit, with the port's column only where no column enters."""
    cooling_config, make_cooling_params = cases.model_b_case(name)
    golden = GOLDEN_MAIN[f"{name}/{tag}/pressure"]
    config = SimulationConfig(
        dimensionality=3, cooling_config=cooling_config, backend_config=BackendConfig(backend=NATIVE_JAX),
        grid_spacing=cases.GRID_SPACING, boundary_handling=GHOST_CELLS, num_ghost_cells=2,
    )  # fmt: skip
    registered_variables = get_registered_variables(config)

    def pressure():
        with _precision(tag):
            centres = cases.cell_centers(DTYPES[tag])
            cooling_params = make_cooling_params(centres)
            params = SimulationParams(gamma=cases.GAMMA, cooling_params=cooling_params)
            state = cases.model_b_state(cooling_params, DTYPES[tag])
            cooled = post_step_updates(
                state, cases.TIME_STEP, config, params, centres, registered_variables, cases.TIME
            )
            return np.asarray(cooled[registered_variables.pressure_index])

    box_only = pressure()
    if name in CASES_WITH_A_COLUMN:
        assert np.max(np.abs(box_only / golden - 1.0)) > 1e-3
    else:
        _assert_golden(box_only, golden, _kind(name), tag)
    mains_column()
    _assert_golden(pressure(), golden, _kind(name), tag)


# -------------------------------------------------------------
# ==================== the number of layers ===================
# -------------------------------------------------------------


@pytest.mark.parametrize("placement", [COOLING_OPERATOR_SPLIT, COOLING_IN_RK_STAGES], ids=["split", "stages"])
@pytest.mark.parametrize("attenuation", [FUV_ATTENUATION_LINE_OF_SIGHT, FUV_ATTENUATION_SLAB], ids=["los", "slab"])
@pytest.mark.parametrize("mhd", [False, True], ids=["hydro", "mhd"])
def test_field_does_not_depend_on_the_ghost_layers(monkeypatch, mains_column, mhd, attenuation, placement):
    """The field with the layers of the run, with eight more and of the box without ghost cells is the same; with main's
    column it depends on the layers."""
    options = dict(mhd=mhd, attenuation=attenuation, placement=placement)
    state, config, params, registered_variables = _model_b(**options)
    layers = config.num_ghost_cells
    if placement == COOLING_OPERATOR_SPLIT:  # the numerics of CGOLS
        assert layers == (MHD_LAYERS if mhd else HYDRO_LAYERS)
    centres = [jnp.asarray((np.arange(n) + 0.5) * cases.GRID_SPACING) for n in SHAPE]
    of_the_box = np.asarray(jax.jit(cooling.fuv_radiation_field, static_argnums=(3, 4, 7))(
        state[registered_variables.density_index], state[registered_variables.pressure_index],
        params.cooling_params.fuv_source_params, attenuation, True,
        HelperData(cell_centers_x=centres[0], cell_centers_y=centres[1], cell_centers_z=centres[2]), TIME, 0,
    ))  # fmt: skip

    def fields():
        return [
            _field_of_the_cooling(monkeypatch, state, config._replace(num_ghost_cells=count), params,
                                  registered_variables)
            for count in (layers, layers + 8)
        ]  # fmt: skip

    for field in fields():
        np.testing.assert_allclose(field, of_the_box, rtol=1e-13)
    mains_column()
    fewer, more = fields()
    if attenuation == FUV_ATTENUATION_LINE_OF_SIGHT:  # the disk term rises with the column, the slab factor falls
        assert np.all(fewer > of_the_box) and np.all(more > fewer)
    # measured: 10 % with 4 layers, 26 % with 12, 38 % with 20
    assert np.max(np.abs(fewer / of_the_box - 1.0)) > (0.2 if layers == MHD_LAYERS else 0.08)
    assert np.max(np.abs(more / of_the_box - 1.0)) > (0.3 if layers == MHD_LAYERS else 0.2)


def test_field_with_mhd_equals_the_field_without(monkeypatch, mains_column):
    """The same gas has the same field with twelve ghost layers (MHD) as with four (hydrodynamics). With main's column
    MHD's excess would be 2.6 times that of the hydrodynamics (26 % and 10 %)."""

    def fields():
        problems = [_model_b(mhd=mhd) for mhd in (False, True)]
        assert [problem[1].num_ghost_cells for problem in problems] == [HYDRO_LAYERS, MHD_LAYERS]
        return [_field_of_the_cooling(monkeypatch, *problem) for problem in problems]

    hydro, mhd = fields()
    np.testing.assert_allclose(mhd, hydro, rtol=1e-13)
    mains_column()
    hydro_main, mhd_main = fields()
    assert np.max(mhd_main / mhd - 1.0) > 2.5 * np.max(hydro_main / hydro - 1.0)


@pytest.mark.parametrize("solver, placement", [("fd", COOLING_OPERATOR_SPLIT), ("vl2", COOLING_IN_RK_STAGES)],
                         ids=["fd-split", "vl2-stages"])  # fmt: skip
def test_run_does_not_depend_on_the_ghost_layers(mains_column, solver, placement):
    """Two steps of a run with the layers of ``finalize_config`` and with eight more end in the same state, to rounding;
    with main's column they do not."""
    state, config, params, registered_variables = _model_b(solver=solver, placement=placement)

    def difference():
        fewer, more = (
            time_integration(state, config._replace(num_ghost_cells=count), params, registered_variables)
            for count in (config.num_ghost_cells, config.num_ghost_cells + 8)
        )
        assert np.all(np.isfinite(np.asarray(fewer)))
        return _largest_relative_difference(more, fewer)

    assert difference() <= COMPOSITION_TOLERANCE
    mains_column()
    assert difference() > 1e-6


# -------------------------------------------------------------
# ==================== what does not change ===================
# -------------------------------------------------------------


def test_periodic_box_is_unchanged(mains_column):
    """A periodic box carries no ghost cells: the run is the one with main's column to rounding (the
    sum is written in another way)."""
    problem = _model_b(boundary=PERIODIC_BOUNDARY)
    assert problem[1].num_ghost_cells == 0
    final = np.asarray(time_integration(*problem))
    mains_column()
    assert _largest_relative_difference(time_integration(*problem), final) <= COMPOSITION_TOLERANCE


@pytest.mark.parametrize("cooled", [True, False], ids=["uniform_heating", "no_cooling"])
def test_without_fuv_heating_nothing_changes(mains_column, cooled):
    """Without FUV heating a run on ghost cells traces the same program as with main's column (with it, it does not)."""

    def program(**options):
        state, config, params, registered_variables = _model_b(**options)
        padded, helper_data = _pad(state, config, params, registered_variables), _helper_data(config)
        text = str(jax.make_jaxpr(lambda padded: time_integration_module._integrate_core(
            config, params, registered_variables, helper_data, None,
            time_integration_module.LoopState(padded, None, None), state.shape,
        ))(padded))  # fmt: skip
        return re.sub(r"0x[0-9a-f]+", "0x", text)

    uniform = cases.model_b_cooling_config(fuv_point_source_heating=False, fuv_disk_source=False)
    options = dict(cooling_config=uniform if cooled else CoolingConfig())
    without, with_fuv = program(**options), program()
    mains_column()
    assert program(**options) == without
    assert program() != with_fuv


@pytest.mark.parametrize(
    "heating, attenuation, disk_source, needed",
    [
        (True, FUV_ATTENUATION_LINE_OF_SIGHT, True, True),
        (True, FUV_ATTENUATION_NONE, True, True),
        (True, FUV_ATTENUATION_SLAB, False, True),
        (True, FUV_ATTENUATION_LINE_OF_SIGHT, False, False),
        (True, FUV_ATTENUATION_LOCAL_JEANS, False, False),
        (False, FUV_ATTENUATION_SLAB, True, False),
    ],
    ids=["los_disk", "disk", "slab", "los", "jeans", "no_fuv_heating"],
)
def test_a_column_needs_the_number_of_ghost_cells(heating, attenuation, disk_source, needed):
    """``update_pressure_by_cooling`` without ``num_ghost_cells`` raises where the FUV heating reads a gas column (the
    disk term, the slab attenuation); without one the pressures are those of a caller that gives the number."""
    state, config, params, registered_variables = _model_b(attenuation=attenuation)
    options = config.cooling_config._replace(fuv_point_source_heating=heating, fuv_disk_source=disk_source)

    def cooled(**count):
        return cooling.update_pressure_by_cooling(
            _pad(state, config, params, registered_variables), registered_variables, options, params, DT,
            grid_spacing=config.grid_spacing, helper_data=_helper_data(config), time=TIME, **count,
        )  # fmt: skip

    given = cooled(num_ghost_cells=cooling.gas_column_ghost_cells(config))
    if needed:
        with pytest.raises(ValueError, match="num_ghost_cells must be given"):
            cooled()
    else:
        np.testing.assert_array_equal(np.asarray(cooled()), np.asarray(given))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("length", [1, 2, 3, 7, 64, 127, 136, 800, 2041])
def test_fixed_order_sum(length, dtype):
    """The sum of an even or odd number of values equals ``jnp.sum`` to rounding, and exactly for whole numbers."""
    rng = np.random.default_rng(length)
    values = jnp.asarray(10.0 ** rng.uniform(-3.0, 3.0, (5, 3, length)), dtype)
    total = cooling.fixed_order_sum(values)
    assert total.shape == (5, 3, 1) and total.dtype == values.dtype
    exact = np.sum(np.asarray(values, np.longdouble), axis=-1, keepdims=True)
    # one rounding per level of the tree
    levels = int(np.ceil(np.log2(length)))
    assert np.max(np.abs(np.asarray(total, np.longdouble) / exact - 1.0)) <= levels * np.finfo(dtype).eps
    whole = jnp.asarray(rng.integers(-1000, 1000, (5, 3, length)), dtype)
    np.testing.assert_array_equal(
        np.asarray(cooling.fixed_order_sum(whole)), np.asarray(jnp.sum(whole, axis=-1, keepdims=True))
    )


_REDUCTION = r"\b(?:reduce|reduce-window|reduce-scatter|all-reduce|all-gather|dot)(?:-start)?\("


@pytest.mark.parametrize("attenuation", [FUV_ATTENUATION_LINE_OF_SIGHT, FUV_ATTENUATION_SLAB], ids=["los", "slab"])
def test_no_reduction_in_the_program(mains_column, attenuation):
    """The compiled cooling of a step holds no reduction (nor a matrix product, for which XLA has a choice as well),
    so there is no order of a sum for the compiler to pick. With main's column there is one."""
    state, config, params, registered_variables = _model_b(attenuation=attenuation)
    padded, helper_data = _pad(state, config, params, registered_variables), _helper_data(config)

    def program():
        return jax.jit(
            lambda padded: post_step_updates(padded, DT, config, params, helper_data, registered_variables, TIME)
        ).lower(padded).compile().as_text()  # fmt: skip

    assert not re.findall(_REDUCTION, program())
    mains_column()
    assert re.findall(_REDUCTION, program())


@pytest.mark.devices(4)
@pytest.mark.parametrize("split", [(2, 2, 1), (1, 2, 2), (1, 1, 4)], ids=str)
def test_column_on_a_split_axis(split):
    """The disk term on a mesh, also split along the column (no run does that): equal to one device bit for bit, and
    the compiled program holds no reduction and gathers nothing. Split along z the finished column sits on one device
    and reaches the others through an all-reduce in which they hold zeros: no order enters there."""
    state, config, params, registered_variables = _model_b()
    density = _pad(state, config, params, registered_variables)[registered_variables.density_index]
    source = params.cooling_params.fuv_source_params

    def disk(density):
        return cooling.fuv_disk_field(density, source, cases.GRID_SPACING, config.num_ghost_cells)

    whole = _sharding(split)
    sharding = NamedSharding(whole.mesh, PartitionSpec(*whole.spec[1:]))
    placed = jax.device_put(density, sharding)
    compiled = jax.jit(disk, out_shardings=sharding).lower(placed).compile()
    found = [line for line in compiled.as_text().splitlines() if re.search(_REDUCTION, line)]
    assert len(found) == int(split[2] > 1)
    assert all("all-reduce(" in line and "broadcast_in_dim" in line for line in found)
    np.testing.assert_array_equal(np.asarray(compiled(placed)), np.asarray(jax.jit(disk)(density)))


@pytest.mark.devices(4)
def test_on_four_devices(mains_column):
    """The cooling of a step on a 2 x 2 split in x and y equals one device. The columns run along z, which is not
    split: the compiled program gathers nothing and communicates as with main's column (the only messages are those of
    the distances to the source, functions of x and y)."""
    state, config, params, registered_variables = _model_b()
    padded, helper_data = _pad(state, config, params, registered_variables), _helper_data(config)

    def cooled(padded):
        return post_step_updates(padded, DT, config, params, helper_data, registered_variables, TIME)

    one = np.asarray(jax.jit(cooled)(padded))
    assert np.any(one != np.asarray(padded))
    sharding = _sharding()
    split_state = jax.device_put(padded, sharding)

    def compile_split():
        return jax.jit(cooled, out_shardings=sharding).lower(split_state).compile()

    def messages(compiled):
        collectives = "all-gather|all-reduce|all-to-all|collective-permute|collective-broadcast|reduce-scatter"
        return sorted(re.findall(rf"= (\S+) ({collectives})(?:-start)?\(", compiled.as_text()))

    compiled = compile_split()
    assert _largest_relative_difference(compiled(split_state), one) <= COMPOSITION_TOLERANCE
    of_the_box = messages(compiled)
    assert not [message for message in of_the_box if message[1] != "collective-permute"]
    mains_column()
    assert messages(compile_split()) == of_the_box


def print_hashes():
    """The child of ``test_two_processes_agree``: hashes of the gas column and of one cooling update in float32 on 64 x
    64 x 128 cells, and whether the compiled program holds a reduction."""
    state, config, params, registered_variables = _model_b(shape=(64, 64, 128))
    padded, helper_data = _pad(state, config, params, registered_variables), _helper_data(config)
    layers = config.num_ghost_cells
    compiled = jax.jit(
        lambda padded: post_step_updates(padded, DT, config, params, helper_data, registered_variables, TIME)
    ).lower(padded).compile()  # fmt: skip
    results = dict(
        input=padded,
        column=jax.jit(lambda density: cooling._gas_column(density, cases.GRID_SPACING, layers))(padded[0]),
        cooling=compiled(padded),
    )
    assert results["cooling"].dtype == jnp.float32
    report = {name: hashlib.sha1(np.asarray(value).tobytes()).hexdigest() for name, value in results.items()}
    report.update(reductions=len(re.findall(_REDUCTION, compiled.as_text())), backend=jax.default_backend())
    print("RESULT", json.dumps(report))


def _hashes_of_a_process():
    # XLA's default options: with --xla_gpu_autotune_level=0 every sum is the same in every process
    flags = re.sub(r"--xla_gpu_autotune_level=\d+", "", os.environ.get("XLA_FLAGS", ""))
    environment = {
        **os.environ, "XLA_FLAGS": flags, "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "PYTHONPATH": os.pathsep.join([_REPO, _HERE, os.environ.get("PYTHONPATH", "")]),
    }  # fmt: skip
    process = subprocess.run(
        [sys.executable, "-c", "import test_fuv_gas_column; test_fuv_gas_column.print_hashes()"],
        env=environment, capture_output=True, text=True, timeout=900,
    )  # fmt: skip
    assert process.returncode == 0, process.stderr[-2000:]
    (line,) = re.findall(r"^RESULT (.*)$", process.stdout, re.MULTILINE)
    return json.loads(line)


@pytest.mark.gpu
def test_two_processes_agree():
    """The gas column and one cooling update of model B are the same bytes in two fresh processes. Two processes meet
    XLA's other choice only now and then (with ``jnp.sum`` 1 of 10 for the column, 4 of 10 for the cooling), so the
    test also checks the reason: no reduction in the compiled program."""
    first, second = _hashes_of_a_process(), _hashes_of_a_process()
    assert first["backend"] == "gpu"
    assert first == second
    assert first["reductions"] == 0


# -------------------------------------------------------------
# ========================= the driver ========================
# -------------------------------------------------------------

#: Builds the driver's initial state and prints, for the layers of the run, the excess of main's field over the port's
#: (relative): the smallest, the largest of the disk term and of the total field, the largest of the disk term within
#: 4 kpc of the axis, the part of the box area above 1 %, and of the heating of the box.
_CHILD_FIELD = """
import importlib, json, os, sys
sys.path.insert(0, sys.argv[1])
import cgols
import jax.numpy as jnp
import numpy as np
from astronomix._modules._cooling import _cooling as cooling
from astronomix.data_classes.simulation_helper_data import _helper_data_requirements, get_helper_data

time_integration = importlib.import_module("astronomix.time_stepping.time_integration")
state, config, params, registry = cgols.build_initial_conditions()
layers, options = config.num_ghost_cells, config.cooling_config
padded = time_integration._prepare_padded_state(state, config, params, registry)
helper_data = get_helper_data(config, None, padded=True, requirements=_helper_data_requirements(config))
box = (slice(layers, -layers),) * 3
source = params.cooling_params.fuv_source_params

def fields():
    density, pressure = padded[registry.density_index], padded[registry.pressure_index]
    count = cooling.gas_column_ghost_cells(config)
    total = cooling.fuv_radiation_field(
        density, pressure, source, options.fuv_attenuation, options.fuv_disk_source, helper_data, 0.0, count
    )
    disk = cooling.fuv_disk_field(density, source, config.grid_spacing, count)
    return [np.asarray(field[box], np.float64) for field in (total, disk)]

total, disk = fields()
sys.path.insert(0, os.environ["REVERT_FOLDER"])
from revert_fuv_column import revert_fuv_column
revert_fuv_column()
total_main, disk_main = fields()
excess, disk_excess = total_main / total - 1.0, (disk_main / disk - 1.0)[:, :, 0]
cells = excess.shape[0]
x = (np.arange(cells) + 0.5) / cells * 10.0 - 5.0
radius = np.hypot(x[:, None], x[None, :])
composition = params.cooling_params
temperature = cooling.get_temperature_from_pressure(
    state[registry.density_index], state[registry.pressure_index], composition.hydrogen_mass_fraction,
    composition.metal_mass_fraction, composition.mean_molecular_weight,
)
heating = np.asarray(state[registry.density_index] * jnp.interp(
    jnp.log10(temperature), composition.heating_log10_T_table, composition.heating_factor_table
), np.float64)
print("RESULT", json.dumps(dict(
    layers=layers, smallest=excess.min(), smallest_disk=disk_excess.min(), total=excess.max(), disk=disk_excess.max(),
    inner=disk_excess[radius < 4.0].max(), area=(disk_excess > 0.01).mean(),
    heating=(heating * total_main).sum() / (heating * total).sum() - 1.0,
)))
"""


@pytest.mark.slow
@pytest.mark.parametrize(
    "mhd, layers, disk, total, inner, area, heating",
    [
        (False, HYDRO_LAYERS, 0.156, 0.114, 1.03e-3, 0.207, 7.9e-4),
        (True, MHD_LAYERS, 0.487, 0.357, 3.09e-3, 0.328, 6.2e-4),
    ],
    ids=["hydro", "mhd"],
)
def test_driver_against_mains_column(tmp_path, mhd, layers, disk, total, inner, area, heating):
    """Model B's initial state at 32 x 32 x 64 cells (float32): main's field exceeds the port's by up to 15.6 % (disk
    term) and 11.4 % (total field) in the columns outside the disk, a fifth of the box area, and nowhere is it lower;
    within 4 kpc of the axis the disk term is the same to 1e-3, and so is the heating of the box. With main's column
    and MHD's twelve layers the excess would be 49 % and 36 %."""
    process = _import_driver(
        tmp_path, _CHILD_FIELD, CGOLS_IC_MODE="insitu", CGOLS_COOLING="1", CGOLS_COOLING_DT_LIMIT="0",
        CGOLS_COOLING_SUBCYCLES="32", CGOLS_MHD=str(int(mhd)), REVERT_FOLDER=os.path.join(_REPO, "port", "e2e"),
    )  # fmt: skip
    assert process.returncode == 0, process.stderr[-2000:]
    (line,) = re.findall(r"^RESULT (.*)$", process.stdout, re.MULTILINE)
    result = json.loads(line)
    assert result["layers"] == layers
    assert result["smallest"] >= 0.0 and result["smallest_disk"] >= 0.0
    for name, value in dict(disk=disk, total=total, inner=inner, area=area, heating=heating).items():
        assert result[name] == pytest.approx(value, rel=0.02), name
