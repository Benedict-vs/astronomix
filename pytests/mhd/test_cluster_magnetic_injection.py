"""
The operator-split magnetic loops at the CGOLS feedback clusters
(``SimulationConfig.magnetic_injection_config``).

Checks that the discrete curl of the edge vector potential has zero CT
divergence, that one correlation window puts ``eps / (1 - eps)`` times the
schedule's energy rate into a field-free box (one cluster and several clusters
with unequal shares), that every non-magnetic row is left bit for bit, that the
increment is linear in the step (two half steps = one step), that the loop axes
are a deterministic, isotropic function of (seed, slot, occupant, window), that
empty slots inject nothing, that full time steps with the wind and the
injection keep div B at round-off, and that the injection on a state sharded
over two CPU devices equals the unsharded one.

    JAX_PLATFORMS=cpu python -m pytest pytests/mhd/test_cluster_magnetic_injection.py
"""

# ==== GPU selection ====
import os
if os.environ.get("CUDA_VISIBLE_DEVICES") is None and os.environ.get("JAX_PLATFORMS") != "cpu":
    from autocvd import autocvd
    autocvd(num_gpus=1)
# ruff: noqa: E402
# =======================

# general
import subprocess
import sys
import textwrap

# numerics
import numpy as np

# testing
import pytest

# jax
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

# astronomix constants
from astronomix.option_classes.simulation_config import (
    DOUBLE_PRECISION,
    FINITE_DIFFERENCE,
    IDEAL_GAS,
    PERIODIC_BOUNDARY,
)
from astronomix._modules._cgols_wind.cgols_wind_options import CLUSTER_SPHERES

# astronomix containers
from astronomix.option_classes.simulation_config import (
    BoundarySettings,
    BoundarySettings1D,
    SimulationConfig,
)
from astronomix.option_classes.simulation_params import SimulationParams
from astronomix._modules._cgols_wind.cgols_wind_options import (
    CGOLSClusterParams,
    CGOLSWindConfig,
    CGOLSWindParams,
)
from astronomix._modules._magnetic_injection.magnetic_injection_options import (
    POLOIDAL_LOOP,
    TOROIDAL_LOOP,
    MagneticInjectionConfig,
    MagneticInjectionParams,
)

# astronomix functions
from astronomix._modules._magnetic_injection._magnetic_injection import (
    LOOP_ENERGY_INTEGRAL_OVER_RADIUS,
    inject_cluster_magnetic_fields,
    interface_field_increment,
    loop_axes,
)
from astronomix._spatial_operators._differencing import finite_difference_int6
from astronomix.data_classes.simulation_helper_data import get_helper_data
from astronomix.initial_condition_generation.construct_primitive_state import (
    construct_primitive_state,
)
from astronomix.option_classes.simulation_config import finalize_config
from astronomix.time_stepping.time_integration import time_integration
from astronomix.variable_registry.registered_variables import get_registered_variables

NUM_CELLS = 32
EDOT = 3.0  # thermal energy rate of the schedule (code units)
EPSILON_B = 1e-2
TAU = 0.05


def _config(num_cells=NUM_CELLS, injection=True, seed=7, shape=TOROIDAL_LOOP):
    """A periodic 3D ideal-gas FD MHD configuration (float64) with the CGOLS
    cluster wind and the cluster magnetic loops."""
    periodic = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)
    return SimulationConfig(
        solver_mode=FINITE_DIFFERENCE,
        dimensionality=3,
        mhd=True,
        equation_of_state=IDEAL_GAS,
        num_cells=num_cells,
        box_size=1.0,
        boundary_settings=BoundarySettings(periodic, periodic, periodic),
        numerical_precision=DOUBLE_PRECISION,
        cgols_wind_config=CGOLSWindConfig(
            cgols_wind=True, injection_geometry=CLUSTER_SPHERES
        ),
        magnetic_injection_config=MagneticInjectionConfig(
            magnetic_injection=injection, seed=seed, loop_shape=shape
        ),
        progress_bar=False,
    )


def _clusters(offsets, shares, births=None):
    """Static clusters at ``offsets`` (from the box centre), one occupant per
    slot unless ``births`` gives ``(num_occupants, num_slots)`` birth times."""
    offsets = np.asarray(offsets, dtype=float)
    num_slots = offsets.shape[0]
    if births is None:
        births = np.zeros((1, num_slots))
    births = np.asarray(births, dtype=float)
    num_occupants = births.shape[0]

    def per_occupant(values):
        return jnp.asarray(np.broadcast_to(values, (num_occupants, num_slots)))

    radius = np.hypot(offsets[:, 0], offsets[:, 1])
    azimuth = np.arctan2(offsets[:, 1], offsets[:, 0])
    return CGOLSClusterParams(
        cluster_radius=0.1,
        birth_times=jnp.asarray(births),
        radii=per_occupant(radius),
        azimuths=per_occupant(azimuth),
        heights=per_occupant(offsets[:, 2]),
        angular_velocities=per_occupant(np.zeros(num_slots)),
        rate_fractions=per_occupant(np.asarray(shares, dtype=float)),
    )


def _params(clusters, loop_radius=0.15):
    return SimulationParams(
        gamma=5.0 / 3.0,
        minimum_density=1e-10,
        minimum_pressure=1e-12,
        cgols_wind_params=CGOLSWindParams(
            schedule_times=jnp.array([0.0, 100.0]),
            schedule_mass_rates=jnp.array([0.0, 0.0]),
            schedule_energy_rates=jnp.array([EDOT, EDOT]),
            clusters=clusters,
        ),
        magnetic_injection_params=MagneticInjectionParams(
            epsilon_b=EPSILON_B, correlation_time=TAU, loop_radius=loop_radius
        ),
    )


def _uniform_state(config, registered_variables, seed=None):
    """Unit density and pressure at rest and field-free, or with a random
    density, velocity, pressure and divergence-free field for ``seed``."""
    n = config.num_cells
    shape = (n, n, n)
    if seed is None:
        density = jnp.ones(shape)
        pressure = jnp.ones(shape)
        velocity = (jnp.zeros(shape),) * 3
        faces = (jnp.zeros(shape),) * 3
    else:
        keys = jax.random.split(jax.random.key(seed), 8)
        density = 1.0 + 0.5 * jax.random.uniform(keys[0], shape)
        pressure = 1.0 + 0.5 * jax.random.uniform(keys[1], shape)
        velocity = tuple(0.1 * jax.random.normal(k, shape) for k in keys[2:5])
        potential = tuple(0.01 * jax.random.normal(k, shape) for k in keys[5:8])
        faces = interface_field_increment(*potential, 1.0 / n)
    centres = tuple(
        (np.roll(f, 1, axis) + f) / 2 for axis, f in enumerate(faces)
    )
    return construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=density,
        velocity_x=velocity[0],
        velocity_y=velocity[1],
        velocity_z=velocity[2],
        gas_pressure=pressure,
        magnetic_field_x=centres[0],
        magnetic_field_y=centres[1],
        magnetic_field_z=centres[2],
        interface_magnetic_field_x=faces[0],
        interface_magnetic_field_y=faces[1],
        interface_magnetic_field_z=faces[2],
    )


def _setup(clusters, num_cells=NUM_CELLS, seed=None, loop_radius=0.15, shape=TOROIDAL_LOOP):
    config = _config(num_cells, shape=shape)
    registered_variables = get_registered_variables(config)
    state = _uniform_state(config, registered_variables, seed)
    config = finalize_config(config, state.shape)
    helper_data = get_helper_data(config)
    params = _params(clusters, loop_radius)
    return config, registered_variables, state, helper_data, params


def _inject(setup, dt, time):
    config, registered_variables, state, helper_data, params = setup
    return inject_cluster_magnetic_fields(
        state, jnp.asarray(dt), config, params, registered_variables, helper_data,
        jnp.asarray(time),
    )


def _cell_magnetic_energy(state, registered_variables, dx):
    b = registered_variables.magnetic_index
    return 0.5 * float(jnp.sum(state[b.x] ** 2 + state[b.y] ** 2 + state[b.z] ** 2)) * dx**3


def _face_divergence(state, registered_variables):
    f = registered_variables.interface_magnetic_field_index
    return (
        finite_difference_int6(state[f.x], 0)
        + finite_difference_int6(state[f.y], 1)
        + finite_difference_int6(state[f.z], 2)
    )


def test_curl_of_edge_potential_has_zero_ct_divergence():
    keys = jax.random.split(jax.random.key(0), 3)
    potential = tuple(jax.random.normal(k, (NUM_CELLS,) * 3) for k in keys)
    db = interface_field_increment(*potential, 1.0 / NUM_CELLS)
    divergence = sum(finite_difference_int6(component, axis) for axis, component in enumerate(db))
    scale = max(float(jnp.max(jnp.abs(component))) for component in db)
    assert float(jnp.max(jnp.abs(divergence))) < 1e-13 * scale


SHAPES = pytest.mark.parametrize("shape", [TOROIDAL_LOOP, POLOIDAL_LOOP], ids=["toroidal", "poloidal"])


@SHAPES
@pytest.mark.parametrize("loop_radius_cells, tolerance", [(8, 0.03), (5, 0.08)])
def test_one_window_injects_eps_edot_tau(loop_radius_cells, tolerance, shape):
    """One cluster, one whole window in one step, field-free box."""
    dx = 1.0 / NUM_CELLS
    setup = _setup(
        _clusters([[0.0, 0.0, 0.0]], [1.0]), loop_radius=loop_radius_cells * dx, shape=shape
    )
    new_state = _inject(setup, TAU, 0.5 * TAU)
    registered_variables = setup[1]
    measured = _cell_magnetic_energy(new_state, registered_variables, dx)
    expected = EPSILON_B / (1.0 - EPSILON_B) * EDOT * TAU
    print(f"shape {shape}, R = {loop_radius_cells} dx: E_B / expected = {measured / expected:.4f}")
    assert abs(measured / expected - 1.0) < tolerance
    assert float(jnp.max(jnp.abs(_face_divergence(new_state, registered_variables)))) < 1e-12


@SHAPES
def test_several_clusters_share_the_rate(shape):
    """Three separated clusters with shares 1 : 2 : 1; energy per sphere."""
    dx = 1.0 / NUM_CELLS
    offsets = [[-0.22, -0.2, 0.0], [0.25, 0.0, 0.1], [-0.1, 0.25, -0.2]]
    shares = [1.0, 2.0, 1.0]
    loop_radius = 6 * dx  # every loop inside the (periodic) box
    setup = _setup(_clusters(offsets, shares), loop_radius=loop_radius, shape=shape)
    config, registered_variables, _, helper_data, _ = setup
    new_state = _inject(setup, TAU, 0.5 * TAU)

    expected_total = EPSILON_B / (1.0 - EPSILON_B) * EDOT * TAU
    b = registered_variables.magnetic_index
    energy_density = 0.5 * (new_state[b.x] ** 2 + new_state[b.y] ** 2 + new_state[b.z] ** 2)
    x = helper_data.cell_centers_x[:, None, None]
    y = helper_data.cell_centers_y[None, :, None]
    z = helper_data.cell_centers_z[None, None, :]
    for offset, share in zip(offsets, shares):
        distance = jnp.sqrt((x - 0.5 - offset[0]) ** 2 + (y - 0.5 - offset[1]) ** 2 + (z - 0.5 - offset[2]) ** 2)
        local = float(jnp.sum(jnp.where(distance < loop_radius + 3 * dx, energy_density, 0.0))) * dx**3
        ratio = local / (expected_total * share / sum(shares))
        print(f"cluster share {share}: E_B / expected = {ratio:.4f}")
        assert abs(ratio - 1.0) < 0.05
    total = _cell_magnetic_energy(new_state, registered_variables, dx)
    assert abs(total / expected_total - 1.0) < 0.05


@SHAPES
def test_non_magnetic_rows_are_unchanged(shape):
    setup = _setup(_clusters([[0.0, 0.0, 0.0]], [1.0]), seed=3, shape=shape)
    state = setup[2]
    registered_variables = setup[1]
    new_state = _inject(setup, 0.3 * TAU, 0.2 * TAU)
    magnetic_rows = set(registered_variables.magnetic_index) | set(
        registered_variables.interface_magnetic_field_index
    )
    for row in range(state.shape[0]):
        if row in magnetic_rows:
            assert not np.array_equal(np.asarray(new_state[row]), np.asarray(state[row]))
        else:
            np.testing.assert_array_equal(np.asarray(new_state[row]), np.asarray(state[row]))


@SHAPES
def test_two_half_steps_equal_one_step(shape):
    setup = _setup(
        _clusters([[0.0, 0.0, 0.0], [0.2, 0.1, -0.1]], [1.0, 3.0]), seed=4, shape=shape
    )
    config, registered_variables, state, helper_data, params = setup
    dt = 0.2 * TAU
    one = _inject(setup, dt, 0.3 * TAU)
    half = _inject(setup, 0.5 * dt, 0.3 * TAU)
    two = inject_cluster_magnetic_fields(
        half, jnp.asarray(0.5 * dt), config, params, registered_variables, helper_data,
        jnp.asarray(0.3 * TAU),
    )
    np.testing.assert_allclose(np.asarray(two), np.asarray(one), rtol=0, atol=1e-14)


def test_toroidal_and_poloidal_fields_at_the_centre():
    """Ring: zero field at the centre. Poloidal: 2 a n at the centre, with the
    amplitude a and the axis n of the module's own rate and axis draw."""
    dx = 1.0 / NUM_CELLS
    radius = 8 * dx
    centre = NUM_CELLS // 2  # the cluster sits on the corner of cells 15 and 16
    fields = {}
    for shape in (TOROIDAL_LOOP, POLOIDAL_LOOP):
        setup = _setup(_clusters([[0.0, 0.0, 0.0]], [1.0]), loop_radius=radius, shape=shape)
        state = _inject(setup, TAU, 0.5 * TAU)
        b = setup[1].magnetic_index
        # mean of the 8 cells around the centre
        fields[shape] = np.array([
            float(jnp.mean(state[row][centre - 1:centre + 1, centre - 1:centre + 1, centre - 1:centre + 1]))
            for row in (b.x, b.y, b.z)
        ])
        peak = float(jnp.max(jnp.sqrt(state[b.x] ** 2 + state[b.y] ** 2 + state[b.z] ** 2)))
        fields[(shape, "peak")] = peak
    assert np.linalg.norm(fields[TOROIDAL_LOOP]) < 0.05 * fields[(TOROIDAL_LOOP, "peak")]

    # the poloidal amplitude after one window: E = a^2 I / 2 with I = 1024 pi R^3 / 2079
    energy = EPSILON_B / (1.0 - EPSILON_B) * EDOT * TAU
    amplitude = np.sqrt(2.0 * energy / (1024.0 * np.pi * radius**3 / 2079.0))
    axis = np.asarray(loop_axes(7, jnp.zeros(1, dtype=jnp.int32), jnp.int32(0)))[0]
    centre_field = fields[POLOIDAL_LOOP]
    # the 8-cell mean sits half a cell off the centre: g = (1 - 3/4 dx^2/R^2)^2 ~ 0.98
    np.testing.assert_allclose(centre_field / np.linalg.norm(centre_field), axis, atol=0.02)
    assert abs(np.linalg.norm(centre_field) / (2.0 * amplitude) - 1.0) < 0.05


def test_loop_axes_are_deterministic_and_isotropic():
    occupant = jnp.zeros(4000, dtype=jnp.int32)
    axes = np.asarray(loop_axes(11, occupant, jnp.int32(5)))
    np.testing.assert_array_equal(axes, np.asarray(loop_axes(11, occupant, jnp.int32(5))))
    np.testing.assert_allclose(np.linalg.norm(axes, axis=1), 1.0, rtol=1e-12)
    assert np.all(np.abs(axes.mean(axis=0)) < 0.05)
    np.testing.assert_allclose((axes**2).mean(axis=0), 1.0 / 3.0, atol=0.03)
    # a new window, a new occupant or a new seed redraws the axes
    for other in (
        loop_axes(11, occupant, jnp.int32(6)),
        loop_axes(11, occupant + 1, jnp.int32(5)),
        loop_axes(12, occupant, jnp.int32(5)),
    ):
        assert np.mean(np.abs(np.sum(np.asarray(other) * axes, axis=1))) < 0.6


def test_empty_slots_inject_nothing():
    births = np.array([[1.0, 0.0]])  # slot 0 is born at t = 1
    setup = _setup(_clusters([[-0.25, 0.0, 0.0], [0.25, 0.0, 0.0]], [1.0, 1.0], births))
    registered_variables = setup[1]
    dx = 1.0 / NUM_CELLS
    new_state = _inject(setup, TAU, 0.5 * TAU)
    b = registered_variables.magnetic_index
    left = float(jnp.sum(jnp.abs(new_state[b.x][: NUM_CELLS // 2])))
    right = float(jnp.sum(jnp.abs(new_state[b.x][NUM_CELLS // 2:])))
    assert left < 1e-12 * right
    # the living cluster takes the whole rate
    expected = EPSILON_B / (1.0 - EPSILON_B) * EDOT * TAU
    measured = _cell_magnetic_energy(new_state, registered_variables, dx)
    assert abs(measured / expected - 1.0) < 0.08


@SHAPES
def test_full_steps_keep_divergence_at_round_off(shape):
    """A few full FD MHD steps with the cluster wind and the loops."""
    num_cells = 24
    config = _config(num_cells, shape=shape)
    registered_variables = get_registered_variables(config)
    state = _uniform_state(config, registered_variables)
    config = finalize_config(config, state.shape)
    params = _params(
        _clusters([[0.0, 0.0, 0.0], [0.15, -0.1, 0.05]], [1.0, 1.0]), loop_radius=0.2
    )._replace(t_end=0.02, C_cfl=0.3)
    final = time_integration(state, config, params, registered_variables)
    assert bool(jnp.all(jnp.isfinite(final)))
    dx = 1.0 / num_cells
    energy = _cell_magnetic_energy(final, registered_variables, dx)
    assert energy > 0.0
    f = registered_variables.interface_magnetic_field_index
    field_scale = float(jnp.max(jnp.abs(jnp.stack([final[f.x], final[f.y], final[f.z]]))))
    divergence = float(jnp.max(jnp.abs(_face_divergence(final, registered_variables))))
    print(f"E_B = {energy:.3e}, max|div B| dx / max|B| = {divergence / field_scale:.2e}")
    assert divergence < 1e-11 * field_scale


_SHARDED_SCRIPT = textwrap.dedent(
    """
    import os
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"
    os.environ["JAX_PLATFORMS"] = "cpu"
    import sys
    sys.path.insert(0, {test_dir!r})
    import jax
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    import test_cluster_magnetic_injection as t
    assert jax.device_count() == 2
    setup = t._setup(t._clusters([[0.0, 0.0, 0.0], [0.2, 0.1, -0.1]], [1.0, 3.0]), seed=5)
    reference = np.asarray(t._inject(setup, 0.2 * t.TAU, 0.3 * t.TAU))
    mesh = Mesh(np.array(jax.devices()), ("x",))
    sharded_state = jax.device_put(setup[2], NamedSharding(mesh, PartitionSpec(None, "x")))
    sharded = np.asarray(t._inject((setup[0], setup[1], sharded_state, setup[3], setup[4]), 0.2 * t.TAU, 0.3 * t.TAU))
    print("max difference", np.max(np.abs(sharded - reference)))
    np.testing.assert_allclose(sharded, reference, rtol=0, atol=1e-14)
    """
)


def test_sharded_state_gives_the_same_increment():
    script = _SHARDED_SCRIPT.format(test_dir=os.path.dirname(os.path.abspath(__file__)))
    environment = dict(os.environ, JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="")
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=environment
    )
    assert result.returncode == 0, result.stdout + result.stderr
