"""
Configuration and parameter containers for the cluster magnetic-field injection.

The injection adds, after every hydro step (operator split), one magnetic loop
per living feedback cluster of the CGOLS cluster wind (model C). The loop is the
curl of a vector potential ``A = n a(t) g(r)`` with a random unit axis ``n`` and
the taper ``g(r) = (1 - r^2 / R^2)^2`` for ``r < R`` (zero outside), so the field
``B = grad(g) x n`` is a set of closed rings around the axis through the cluster
centre, confined to the sphere ``r < R``. The discrete curl uses the staggered
differences of the constrained transport, so ``div B`` stays at round-off.

The axis of every cluster is redrawn every ``correlation_time``; within one
window the loop amplitude grows linearly, at the rate that puts
``epsilon_b`` times the cluster's share of the wind's energy rate into the loop
over the window (counted for a field-free sphere). The thermal energy rate of
the wind schedule is meant to be lowered by the same amount by the driver, so
the total stays the schedule's ``Edot`` (see :class:`MagneticInjectionParams`).
"""

# typing
from typing import NamedTuple

# Loop shapes.
#: ``A = n a g(r)``: closed rings around the axis through the cluster centre;
#: zero field at the centre and at ``R``, maximum at ``R / sqrt(3)``.
TOROIDAL_LOOP = 0
#: ``A = a g(r) (n x r)``: a confined dipole; the field runs along ``n``
#: through the centre (maximum ``2 a`` there) and returns near the rim.
POLOIDAL_LOOP = 1


class MagneticInjectionConfig(NamedTuple):
    """Static switches of the cluster magnetic-field injection."""

    #: Inject magnetic loops at the CGOLS feedback clusters after every step.
    #: Needs finite-difference MHD (constrained transport), a 3D grid and the
    #: CGOLS wind with the cluster-sphere geometry.
    magnetic_injection: bool = False

    #: ``TOROIDAL_LOOP`` (default) or ``POLOIDAL_LOOP``.
    loop_shape: int = TOROIDAL_LOOP

    #: Seed of the loop axes. Each axis is a pure function of (seed, slot,
    #: occupant, window), so retried steps and restarts redraw the same axes.
    seed: int = 0


class MagneticInjectionParams(NamedTuple):
    """Dynamic parameters of the cluster magnetic-field injection, code units."""

    #: Magnetic share of the feedback energy, ``Edot_B = epsilon_b * Edot_total``.
    #: The wind schedule passed to the CGOLS wind is assumed to carry the
    #: thermal part only, ``(1 - epsilon_b) * Edot_total``, so the injection
    #: uses ``epsilon_b / (1 - epsilon_b)`` times the schedule's energy rate.
    epsilon_b: float = 1e-3

    #: Time after which every cluster's loop axis is redrawn, code time.
    correlation_time: float = 0.1

    #: Radius ``R`` of the loop taper, code length. Rings close inside it; it
    #: should span at least ~4 cells to keep the loops above the grid scale.
    loop_radius: float = 0.15
