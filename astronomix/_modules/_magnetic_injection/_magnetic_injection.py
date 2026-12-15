"""
Operator-split magnetic-field injection at the CGOLS feedback clusters.

After the hydro step, every living cluster of the CGOLS cluster wind (model C)
adds the increment of a magnetic loop,

    dA = n_k  adot_k  dt  g(|x - x_k|),    g(r) = (1 - r^2 / R^2)^2  (r < R),

(``TOROIDAL_LOOP``, rings around the axis) or ``dA = adot_k dt g (n_k x r)``
(``POLOIDAL_LOOP``, a confined dipole: field along ``n_k`` through the centre,
returning near the rim),

with a random unit axis ``n_k`` that is redrawn every correlation time. The
field increment is the discrete curl of ``dA`` with the staggered sixth-order
interface differences of the constrained transport (``finite_difference_int6``),

    dB_x = (D_y dA_z - D_z dA_y) / dx,   (cyclic),

on the interface fields. The CT divergence ``D_x B_x + D_y B_y + D_z B_z``
of a discrete curl vanishes identically (the shift operators commute), so the
injection leaves ``div B`` at round-off. ``dA_x`` lives on the x edges
``(x_i, y_{j+1/2}, z_{k+1/2})``, ``dA_y`` on ``(x_{i+1/2}, y_j, z_{k+1/2})`` and
``dA_z`` on ``(x_{i+1/2}, y_{j+1/2}, z_k)``, the same edges as the CT EMFs,
so ``D_y dA_z`` lands on the x faces and so on.

The cell-centred field follows by the CT's face-to-centre interpolation of
the increment. The pressure row is not touched: the injected energy is purely
magnetic and the thermal energy, and with it cooling, is unchanged.

Rate. A loop of amplitude ``a`` holds ``E = a^2 I / 2`` with
``I = int |grad g x n|^2 dV = 1024 pi R / 945``. Within one window of length
``tau`` the amplitude grows as ``a = adot t`` with
``adot_k = sqrt(2 f_k Edot_B tau / I) / tau``, so a field-free sphere holds
``f_k Edot_B tau`` at the end of the window (``f_k`` the cluster's rate share).
Field left from earlier windows adds a cross term of random sign.

All quantities are elementwise in the (padded) grid built from the replicated
1D cell-centre axes of the helper data, so the injection shards without any
gather or scatter. Ghost cells receive values too; they are overwritten by the
boundary fill before the next right-hand side, so the loops must stay inside
the domain.
"""

# general
from functools import partial
from typing import Union

# jax
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

# astronomix containers
from astronomix.data_classes.simulation_helper_data import HelperData
from astronomix.option_classes.simulation_config import (
    FINITE_DIFFERENCE,
    STATE_TYPE,
    SimulationConfig,
)
from astronomix.option_classes.simulation_params import SimulationParams
from astronomix.variable_registry.registered_variables import RegisteredVariables

# astronomix modules
from astronomix._modules._cgols_wind.cgols_wind_options import CLUSTER_SPHERES
from astronomix._modules._cgols_wind.cgols_wind_options import CGOLSClusterParams
from astronomix._modules._magnetic_injection.magnetic_injection_options import (
    POLOIDAL_LOOP,
)

# astronomix functions
from astronomix._spatial_operators._differencing import finite_difference_int6
from astronomix._spatial_operators._interpolate import interp_face_to_center

XAXIS = 0
YAXIS = 1
ZAXIS = 2

#: ``int |grad g x n|^2 dV / R`` for ``g = (1 - r^2 / R^2)^2``:
#: ``(8 pi / 3) * 16 * (1/5 - 2/7 + 1/9) = 1024 pi / 945``.
LOOP_ENERGY_INTEGRAL_OVER_RADIUS = 1024.0 * jnp.pi / 945.0

#: The same for the poloidal loop ``A = g (n x r)``, whose field is
#: ``B = [2 g + g' r sin^2] n - g' r cos sin e_perp`` (angle to n):
#: ``int |B|^2 dV = 4 pi R^3 int_0^1 u^2 [4 g^2 + (8/3) g g' r + (2/3) (g' r)^2] du
#: = 1024 pi R^3 / 2079``.
POLOIDAL_LOOP_ENERGY_INTEGRAL_OVER_RADIUS_CUBED = 1024.0 * jnp.pi / 2079.0


def check_magnetic_injection_config(config: SimulationConfig) -> None:
    """Raise if the injection is switched on in a configuration it does not support.

    Args:
        config: The simulation configuration.
    """
    if not config.magnetic_injection_config.magnetic_injection:
        return
    if not config.mhd or config.solver_mode != FINITE_DIFFERENCE:
        raise ValueError(
            "magnetic_injection needs finite-difference MHD (constrained transport)."
        )
    if config.dimensionality != 3:
        raise ValueError("magnetic_injection needs a 3D grid.")
    if not (
        config.cgols_wind_config.cgols_wind
        and config.cgols_wind_config.injection_geometry == CLUSTER_SPHERES
    ):
        raise ValueError(
            "magnetic_injection needs the CGOLS wind with the cluster-sphere geometry."
        )


def living_clusters(
    clusters: CGOLSClusterParams,
    time: Union[float, Float[Array, ""]],
    box_size,
):
    """The living occupant of every cluster slot at ``time``.

    Mirrors the occupant selection of ``_cluster_injection_profile`` in the
    CGOLS wind (kept here so the module stays self-contained).

    Args:
        clusters: The cluster parameters of the CGOLS wind.
        time: The simulation time.
        box_size: The box size (``.x``, ``.y``, ``.z``); the cluster
            coordinates are relative to the box centre.

    Returns:
        ``(occupant, centre_x, centre_y, centre_z, rate_fraction)``, each of
        shape ``(num_slots,)``; dead slots have rate fraction zero and the
        living fractions sum to one.
    """
    num_born = jnp.sum(clusters.birth_times <= time, axis=0)
    alive = num_born > 0
    occupant = jnp.maximum(num_born - 1, 0)

    def _current(per_occupant):
        return jnp.take_along_axis(per_occupant, occupant[None, :], axis=0)[0]

    birth_time = _current(clusters.birth_times)
    radius = _current(clusters.radii)
    azimuth = _current(clusters.azimuths) + _current(clusters.angular_velocities) * (
        time - birth_time
    )
    height = _current(clusters.heights)
    rate_fraction = jnp.where(alive, _current(clusters.rate_fractions), 0.0)
    rate_fraction = rate_fraction / jnp.maximum(jnp.sum(rate_fraction), 1e-30)

    centre_x = box_size.x / 2 + radius * jnp.cos(azimuth)
    centre_y = box_size.y / 2 + radius * jnp.sin(azimuth)
    centre_z = box_size.z / 2 + height
    return occupant, centre_x, centre_y, centre_z, rate_fraction


def loop_axes(seed: int, occupant, window):
    """Unit loop axes, a pure function of (seed, slot, occupant, window).

    Args:
        seed: The static seed (``MagneticInjectionConfig.seed``).
        occupant: The living occupant of every slot, shape ``(num_slots,)``.
        window: The index of the correlation window (scalar integer).

    Returns:
        The axes, shape ``(num_slots, 3)``, isotropically distributed.
    """
    base_key = jax.random.PRNGKey(seed)
    slots = jnp.arange(occupant.shape[0])

    def _axis(slot, slot_occupant):
        key = jax.random.fold_in(base_key, slot)
        key = jax.random.fold_in(key, slot_occupant)
        key = jax.random.fold_in(key, window)
        vector = jax.random.normal(key, (3,))
        return vector / jnp.linalg.norm(vector)

    return jax.vmap(_axis)(slots, occupant)


def vector_potential_increment(
    dt: Float[Array, ""],
    time: Union[float, Float[Array, ""]],
    config: SimulationConfig,
    params: SimulationParams,
    helper_data: HelperData,
):
    """The edge vector-potential increment ``(dA_x, dA_y, dA_z)`` of one step.

    Args:
        dt: The time step.
        time: The time at which the clusters and the rate are evaluated (the
            middle of the step).
        config: The simulation configuration.
        params: The simulation parameters.
        helper_data: The (padded) helper data, uses ``cell_centers_x/y/z``.

    Returns:
        The three edge components on the grid of ``helper_data``.
    """
    wind_params = params.cgols_wind_params
    injection_params = params.magnetic_injection_params
    dx = config.grid_spacing

    occupant, centre_x, centre_y, centre_z, rate_fraction = living_clusters(
        wind_params.clusters, time, config.box_size
    )

    # Rate: the schedule carries the thermal part (1 - eps) of the total Edot.
    epsilon_b = injection_params.epsilon_b
    thermal_edot = jnp.interp(
        time, wind_params.schedule_times, wind_params.schedule_energy_rates
    )
    magnetic_edot = epsilon_b / (1.0 - epsilon_b) * thermal_edot

    tau = injection_params.correlation_time
    radius = injection_params.loop_radius
    if config.magnetic_injection_config.loop_shape == POLOIDAL_LOOP:
        loop_integral = POLOIDAL_LOOP_ENERGY_INTEGRAL_OVER_RADIUS_CUBED * radius**3
    else:
        loop_integral = LOOP_ENERGY_INTEGRAL_OVER_RADIUS * radius
    amplitude_rate = jnp.sqrt(2.0 * rate_fraction * magnetic_edot * tau / loop_integral) / tau

    window = jnp.floor(time / tau).astype(jnp.int32)
    axes = loop_axes(config.magnetic_injection_config.seed, occupant, window)

    # per-slot amplitude increment times the axis, (num_slots, 3)
    increment = (amplitude_rate * dt)[:, None] * axes

    # 1D offsets of cell centres (c) and faces (f) from every slot's centre,
    # (num_slots, N_axis) each
    def _offsets(axis_centres, centres):
        centre_offsets = axis_centres[None, :] - centres[:, None]
        return centre_offsets, centre_offsets + 0.5 * dx

    x_c, x_f = _offsets(helper_data.cell_centers_x, centre_x)
    y_c, y_f = _offsets(helper_data.cell_centers_y, centre_y)
    z_c, z_f = _offsets(helper_data.cell_centers_z, centre_z)

    inverse_radius_squared = 1.0 / radius**2

    def _taper(ox, oy, oz):
        u = 1.0 - inverse_radius_squared * (
            jnp.square(ox)[:, None, None]
            + jnp.square(oy)[None, :, None]
            + jnp.square(oz)[None, None, :]
        )
        return jnp.square(jnp.maximum(u, 0.0))

    def _x(o):
        return o[:, None, None]

    def _y(o):
        return o[None, :, None]

    def _z(o):
        return o[None, None, :]

    poloidal = config.magnetic_injection_config.loop_shape == POLOIDAL_LOOP

    # The slot count is static: the loop unrolls into one fused elementwise
    # pass per component (as in the cluster profile of the wind). Many
    # thousands of slots would want a local-box kernel instead.
    num_slots = occupant.shape[0]
    a_x = 0.0
    a_y = 0.0
    a_z = 0.0
    for slot in range(num_slots):
        n_x, n_y, n_z = increment[slot, 0], increment[slot, 1], increment[slot, 2]
        # each component on its own edges: A_x on (x_c, y_f, z_f), ...
        taper_x = _taper(x_c[slot], y_f[slot], z_f[slot])
        taper_y = _taper(x_f[slot], y_c[slot], z_f[slot])
        taper_z = _taper(x_f[slot], y_f[slot], z_c[slot])
        if poloidal:
            # A = g (n x r'), r' the offset from the cluster centre
            a_x = a_x + taper_x * (n_y * _z(z_f[slot]) - n_z * _y(y_f[slot]))
            a_y = a_y + taper_y * (n_z * _x(x_f[slot]) - n_x * _z(z_f[slot]))
            a_z = a_z + taper_z * (n_x * _y(y_f[slot]) - n_y * _x(x_f[slot]))
        else:
            # A = g n
            a_x = a_x + n_x * taper_x
            a_y = a_y + n_y * taper_y
            a_z = a_z + n_z * taper_z
    return a_x, a_y, a_z


def interface_field_increment(a_x, a_y, a_z, grid_spacing):
    """Discrete curl of an edge vector potential onto the interface fields.

    Uses the CT's staggered sixth-order difference, so the CT divergence of
    the result is zero to round-off.

    Args:
        a_x: ``A_x`` on the x edges ``(i, j+1/2, k+1/2)``.
        a_y: ``A_y`` on the y edges ``(i+1/2, j, k+1/2)``.
        a_z: ``A_z`` on the z edges ``(i+1/2, j+1/2, k)``.
        grid_spacing: The cell size.

    Returns:
        ``(dB_x, dB_y, dB_z)`` on the x, y and z interfaces.
    """
    d = finite_difference_int6
    db_x = (d(a_z, YAXIS) - d(a_y, ZAXIS)) / grid_spacing
    db_y = (d(a_x, ZAXIS) - d(a_z, XAXIS)) / grid_spacing
    db_z = (d(a_y, XAXIS) - d(a_x, YAXIS)) / grid_spacing
    return db_x, db_y, db_z


def _cell_centre_field_increment(db_x, db_y, db_z):
    """The cell-centred increment of interface-field increments (3D).

    The CT's face-to-centre interpolation, which is linear, applied to the
    increment only, so no energy row is touched (the thin wrapper to adapt
    when the CT's cell-centre rebuild changes).
    """
    return (
        interp_face_to_center(db_x, XAXIS),
        interp_face_to_center(db_y, YAXIS),
        interp_face_to_center(db_z, ZAXIS),
    )


@partial(jax.jit, static_argnames=["config", "registered_variables"])
def inject_cluster_magnetic_fields(
    primitive_state: STATE_TYPE,
    dt: Float[Array, ""],
    config: SimulationConfig,
    params: SimulationParams,
    registered_variables: RegisteredVariables,
    helper_data: HelperData,
    time: Union[float, Float[Array, ""]],
) -> STATE_TYPE:
    """Add one step of cluster magnetic loops to the primitive state.

    Args:
        primitive_state: The (padded) primitive state after the hydro update.
        dt: The time step just taken.
        config: The simulation configuration.
        params: The simulation parameters.
        registered_variables: The registered variables.
        helper_data: The (padded) helper data, uses ``cell_centers_x/y/z``.
        time: The middle of the step just taken.

    Returns:
        The primitive state with the loop increments in the interface and
        cell-centred magnetic field rows; all other rows unchanged.
    """
    check_magnetic_injection_config(config)
    dtype = primitive_state.dtype
    a_x, a_y, a_z = vector_potential_increment(dt, time, config, params, helper_data)
    db_x, db_y, db_z = interface_field_increment(
        a_x.astype(dtype), a_y.astype(dtype), a_z.astype(dtype), config.grid_spacing
    )
    dB_x, dB_y, dB_z = _cell_centre_field_increment(db_x, db_y, db_z)

    face = registered_variables.interface_magnetic_field_index
    cell = registered_variables.magnetic_index
    # Six row updates along the (unsharded) variable axis.
    for row, value in (
        (face.x, db_x),
        (face.y, db_y),
        (face.z, db_z),
        (cell.x, dB_x),
        (cell.y, dB_y),
        (cell.z, dB_z),
    ):
        primitive_state = primitive_state.at[row].add(value)
    return primitive_state
