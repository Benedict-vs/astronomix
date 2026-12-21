"""
The fixed inputs of the CGOLS wind golden test (``port/PORT_SPEC.md`` D5, task M1).

``make_golden_cgols_wind.py`` evaluates the fork's wind source and its time-step limit on these inputs with the
fork's library and stores the results; ``test_cgols_wind.py`` evaluates the port on the same inputs and compares.

This module holds only what both libraries share: a padded 3D grid with its helper-data axes, a conserved state,
the schedule, a cluster table, the smooth-disk tables and the cases (injection geometry, overlap, momentum mode and
kernel, as the integers of ``cgols_wind_options``), as plain NumPy arrays and numbers. It imports no ``astronomix``,
so that it serves both libraries.

The grid is 16 x 16 x 24 cells of size 1/16 with two ghost layers (the source and the limit act on the padded
grid). The central sphere has a radius of 4.8 cells; the five cluster slots hold spheres of 2.4 cells, two of them
overlapping, one reaching into the ghost cells of the x edge, one orbiting; a slot is empty until its first birth.
"""

# numerics
import numpy as np

#: Cells per axis, the box extent (cubic cells of size 1/16) and the ghost layers of the padded grid.
NUM_CELLS = (16, 16, 24)
BOX_SIZE = (1.0, 1.0, 1.5)
NUM_GHOST_CELLS = 2
GRID_SPACING = 1.0 / 16.0

#: Adiabatic index and CFL number of the time-step limit.
GAMMA = 5.0 / 3.0
C_CFL = 0.4

#: The stage time step of the source.
DT = 1e-3

#: The times the source is evaluated at: before the onset (no source), on the first ramp, on the second ramp,
#: and on the plateau (the second generation of clusters).
TIMES = (0.0, 0.05, 0.15, 0.5)

#: The piecewise-linear rate schedule (code units).
SCHEDULE_TIMES = np.array([0.0, 0.1, 0.2, 1.0])
SCHEDULE_MASS_RATES = np.array([0.0, 2.0, 10.0, 10.0])
SCHEDULE_ENERGY_RATES = np.array([0.0, 100.0, 500.0, 500.0])

#: The radius of the central sphere.
INJECTION_RADIUS = 0.3

#: The cluster table, ``(num_occupants, num_slots)``.
CLUSTER_RADIUS = 0.15
CLUSTER_BIRTH_TIMES = np.array([[0.0, 0.0, 0.02, 0.1, 0.12], [0.4, 0.45, 0.45, 0.6, 2.0]])
CLUSTER_RADII = np.array([[0.1, 0.18, 0.45, 0.25, 0.3], [0.2, 0.05, 0.3, 0.42, 0.1]])
CLUSTER_AZIMUTHS = np.array([[0.3, 0.55, 0.05, 2.5, 4.0], [1.0, 2.0, 3.0, 4.5, 5.5]])
CLUSTER_HEIGHTS = np.array([[0.0, 0.02, -0.05, 0.08, -0.1], [0.05, -0.02, 0.0, 0.1, 0.03]])
CLUSTER_ANGULAR_VELOCITIES = np.array([[0.0, 2.0, 0.0, 5.0, 1.0], [3.0, 0.0, 0.0, 4.0, 0.0]])
CLUSTER_RATE_FRACTIONS = np.array([[1.0, 2.0, 0.5, 1.5, 1.0], [1.0, 1.0, 3.0, 0.5, 2.0]])

#: Cells per axis of one cluster's cube of the local-box kernel, ``cluster_box_cells(0.15, 1/16)``.
CLUSTER_BOX_CELLS = 8

#: The smooth-disk tables.
DISK_RADII = np.array([0.0, 0.1, 0.25, 0.4])
DISK_SURFACE_DENSITY = np.array([1.0, 0.8, 0.3, 0.05])
DISK_CIRCULAR_VELOCITY = np.array([0.0, 1.0, 1.5, 1.6])
DISK_HEIGHTS = np.array([-0.12, -0.05, 0.0, 0.05, 0.12])
DISK_VERTICAL_PROFILE = np.array([0.0, 0.5, 1.0, 0.5, 0.0])

#: The integers of ``cgols_wind_options``.
CENTRAL_SPHERE, CLUSTER_SPHERES, SMOOTH_DISK = 0, 1, 2
OVERLAP_SUM, OVERLAP_UNION = 0, 1
MOMENTUM_SCALE, MOMENTUM_REST, MOMENTUM_CLUSTER = 0, 1, 2
KERNEL_FULL_GRID, KERNEL_LOCAL_BOX = 0, 1

#: The cases: name -> (injection_geometry, cluster_overlap, cluster_momentum, cluster_kernel).
CASES = {
    "central": (CENTRAL_SPHERE, OVERLAP_SUM, MOMENTUM_SCALE, KERNEL_FULL_GRID),
    "clusters_scale": (CLUSTER_SPHERES, OVERLAP_SUM, MOMENTUM_SCALE, KERNEL_FULL_GRID),
    "clusters_rest": (CLUSTER_SPHERES, OVERLAP_SUM, MOMENTUM_REST, KERNEL_FULL_GRID),
    "clusters_comoving": (CLUSTER_SPHERES, OVERLAP_SUM, MOMENTUM_CLUSTER, KERNEL_FULL_GRID),
    "clusters_union": (CLUSTER_SPHERES, OVERLAP_UNION, MOMENTUM_SCALE, KERNEL_FULL_GRID),
    "clusters_union_comoving": (CLUSTER_SPHERES, OVERLAP_UNION, MOMENTUM_CLUSTER, KERNEL_FULL_GRID),
    "local_scale": (CLUSTER_SPHERES, OVERLAP_SUM, MOMENTUM_SCALE, KERNEL_LOCAL_BOX),
    "local_rest": (CLUSTER_SPHERES, OVERLAP_SUM, MOMENTUM_REST, KERNEL_LOCAL_BOX),
    "local_comoving": (CLUSTER_SPHERES, OVERLAP_SUM, MOMENTUM_CLUSTER, KERNEL_LOCAL_BOX),
    "disk_scale": (SMOOTH_DISK, OVERLAP_SUM, MOMENTUM_SCALE, KERNEL_FULL_GRID),
    "disk_comoving": (SMOOTH_DISK, OVERLAP_SUM, MOMENTUM_CLUSTER, KERNEL_FULL_GRID),
}

#: The settings of the host-side cluster draws whose tables the golden file also holds (keyword arguments of
#: ``ClusterPlacementSettings``), and the angular velocity of the co-rotating draw.
PLACEMENT_SETTINGS = {
    "uniform": dict(num_clusters=8, start_time=0.05, lifetime=0.15, end_time=0.75, seed=3),
    "staggered_power_law": dict(
        num_clusters=6,
        start_time=0.0,
        lifetime=0.4,
        end_time=1.0,
        redraw="staggered",
        radial_profile="exponential",
        radial_scale_length=0.2,
        vertical_profile="gaussian",
        min_separation=0.1,
        mass_function="power_law",
        seed=11,
    ),
    "cholla": dict(num_clusters=8, start_time=0.05, lifetime=0.15, end_time=0.75),
}


def corotation(radius):
    """The angular velocity of the co-rotating draw (a flat rotation curve with a soft core)."""
    return 1.5 / np.sqrt(radius**2 + 0.05**2)


def padded_axes():
    """The cell centres of the padded grid along x, y and z (float64), as the helper data holds them."""
    return tuple(
        (np.arange(num_cells + 2 * NUM_GHOST_CELLS) - NUM_GHOST_CELLS + 0.5) * GRID_SPACING
        for num_cells in NUM_CELLS
    )


def padded_radius():
    """The distance of every padded cell centre to the box centre (float64), the helper data's ``r``."""
    x, y, z = padded_axes()
    return np.sqrt(
        (x[:, None, None] - BOX_SIZE[0] / 2) ** 2
        + (y[None, :, None] - BOX_SIZE[1] / 2) ** 2
        + (z[None, None, :] - BOX_SIZE[2] / 2) ** 2
    )


def conserved_state():
    """
    A conserved hydro state ``(rho, rho v_x, rho v_y, rho v_z, E)`` on the padded grid (float64): positive density
    and energy with a smooth structure plus noise, momenta of both signs.
    """
    rng = np.random.default_rng(20261221)
    shape = tuple(n + 2 * NUM_GHOST_CELLS for n in NUM_CELLS)
    x, y, z = np.meshgrid(*padded_axes(), indexing="ij")
    density = 1.0 + 0.5 * np.sin(4.0 * x) * np.cos(3.0 * z) + 0.2 * rng.random(shape)
    momenta = [0.3 * rng.standard_normal(shape) for _ in range(3)]
    kinetic = 0.5 * sum(m**2 for m in momenta) / density
    energy = kinetic + 2.0 + 0.5 * rng.random(shape)
    return np.stack([density, *momenta, energy])


def primitive_state():
    """The primitive form ``(rho, v_x, v_y, v_z, p)`` of :func:`conserved_state` (float64), for the time-step
    limit."""
    density, *momenta, energy = conserved_state()
    velocities = [m / density for m in momenta]
    kinetic = 0.5 * sum(m * v for m, v in zip(momenta, velocities))
    return np.stack([density, *velocities, (GAMMA - 1.0) * (energy - kinetic)])


#: The device meshes of the local-box kernel on four devices: the mesh shape over the spatial axes (x, y, z), and
#: the padded block of each must hold one cluster's cube.
MESH_SPLITS = {"xy": (2, 2, 1), "xz": (2, 1, 2)}
