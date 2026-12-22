"""
The ghost layers of a chemistry run (``port/PORT_SPEC.md`` D9; review of task M3, finding F4).

The species are advected like passive scalars, in one SSPRK3 sub-step without a boundary fill inside, so they need the
ghost layers of the passive scalars: nine, twelve in 3D after the rounding for the kernels. The fork's main (and the
port before this fix) kept four, and the last right-hand sides read the opposite edge of the padded array.

* ``test_number_of_layers``: what ``finalize_config`` sets, with and without the chemistry, in both finite-difference
  schemes, and none on a periodic box.
* ``test_more_layers_change_nothing``: upstream's rule for the number of layers (``test_ghost_cell_count.py``) with
  the chemistry on: four more layers give the same result with inflow through an open boundary, with outflow, and
  for a rough state between walls; the old four layers do not.
* ``test_sharded_with_ghost_cells``: the inflow run on four devices equals the one on one device.
* ``test_four_layers_equal_main``, ``test_more_layers_against_main`` (golden d of ``make_golden_chemistry.py``): with
  the fork's four layers forced the port ends in main's state bit for bit, so the layers are the only difference; with
  the layers the port sets, the gas is still main's bit for bit and the species differ by at most the bound given.

The runs carry hydrogen and helium without reactions; the reaction call at the end of a run needs diffrax.

    JAX_PLATFORMS=cpu python -m pytest pytests/port/test_chemistry_ghost_cells.py
"""

# general
import functools
import os
import sys

# testing
import pytest

# jax
import jax
import jax.numpy as jnp

# numerics
import numpy as np

# astronomix
from astronomix import (
    SimulationParams,
    construct_primitive_state,
    finalize_config,
    get_registered_variables,
    time_integration,
)
from astronomix.option_classes.simulation_config import (
    OPEN_BOUNDARY,
    REFLECTIVE_BOUNDARY,
    RIEMANN_FLUX,
    SSPRK33,
    BoundarySettings,
    BoundarySettings1D,
    FDSolverConfig,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _chemistry_cases as cases  # noqa: E402
from test_chemistry_port import (  # noqa: E402
    GOLDEN,
    _assert_equal_to_rounding,
    _four_device_sharding,
    _needs,
)

pytestmark = pytest.mark.x64

#: The largest difference of the abundances per unit mass (of order 0.1 to 1) between main (four layers) and the port
#: (twelve) after three steps. Measured: 2.5e-6 with inflow, 6.5e-9 with outflow on every side. The difference is
#: main's wrapped stencil, see ``test_four_layers_equal_main``.
BOUND_AGAINST_MAIN = {"inflow": 5.0e-6, "outflow": 2.0e-8}

#: Two numbers of layers of which both are enough: rounding only (the compiled step depends on the padded shape).
ROUNDING = 1.0e-13


@functools.lru_cache(maxsize=None)
def _boundary_run(name, ghost_layers=None):
    """The final state of an open-boundary run of ``_chemistry_cases.py`` (kept: several tests read it)."""
    return np.asarray(cases.boundary_run(name, ghost_layers))


def _split(state):
    """The gas rows and the species per unit mass of a final state."""
    start = state.shape[0] - len(cases.HYDROGEN_HELIUM)
    return state[:start], state[start:] / state[0][None]


# -------------------------------------------------------------
# ================== the number of layers =====================
# -------------------------------------------------------------


def _finalized(dimensionality, boundary, chemistry=True, **options):
    edge = BoundarySettings1D(boundary, boundary)
    if chemistry:
        options["chemistry_config"] = cases.toy_chemistry(cases.HYDROGEN_HELIUM, cases.Frozen())[0]
    config = cases.simulation_config(
        dimensionality=dimensionality, num_cells=16, box_size=1.0,
        boundary_settings=edge if dimensionality == 1 else BoundarySettings(edge, edge, edge), **options,
    )  # fmt: skip
    return finalize_config(config, (get_registered_variables(config).num_vars,) + (16,) * dimensionality)


@pytest.mark.parametrize("scheme", ["weno", "riemann_flux"])
def test_number_of_layers(scheme):
    """Nine layers in 1D, twelve in 3D, as with a passive scalar; the count without the chemistry is upstream's, a
    larger count of the user is kept, a periodic box has no ghost cells."""
    options = dict(lsrk4=True)
    if scheme == "riemann_flux":
        options = dict(solver_config=FDSolverConfig(scheme=RIEMANN_FLUX, time_integrator=SSPRK33))
    for dimensionality, layers in ((1, 9), (3, 12)):
        assert _finalized(dimensionality, OPEN_BOUNDARY, **options).num_ghost_cells == layers
        without = _finalized(dimensionality, OPEN_BOUNDARY, chemistry=False, **options).num_ghost_cells
        assert without == {("weno", 1): 3, ("weno", 3): 4, ("riemann_flux", 1): 5, ("riemann_flux", 3): 8}[
            scheme, dimensionality
        ]
    assert _finalized(3, OPEN_BOUNDARY, num_ghost_cells=16, **options).num_ghost_cells == 16
    assert _finalized(3, cases.PERIODIC_BOUNDARY, **options).num_ghost_cells == 0


# -------------------------------------------------------------
# =============== more layers change nothing ==================
# -------------------------------------------------------------


@pytest.mark.parametrize("name", cases.BOUNDARY_CASES)
def test_more_layers_change_nothing(name):
    """The layers ``finalize_config`` sets against four more: the same state, whatever flows through the boundaries.
    The old four layers give a different one."""
    _needs("diffrax")
    required = _boundary_run(name)
    assert np.isfinite(required).all()
    np.testing.assert_allclose(required, _boundary_run(name, 16), rtol=0.0, atol=ROUNDING)
    (gas, species), (gas_old, species_old) = _split(required), _split(_boundary_run(name, cases.MAIN_GHOST_LAYERS))
    np.testing.assert_allclose(gas, gas_old, rtol=0.0, atol=ROUNDING)
    assert np.abs(species - species_old).max() > 1e-9


@pytest.mark.parametrize("scheme", ["weno", "riemann_flux"])
def test_more_layers_change_nothing_between_walls(scheme):
    """A rough state (independent values per cell) between reflective walls in 1D, where no rounding for the kernels
    hides a layer too few: nine layers are enough."""
    _needs("diffrax")
    cells, steps = 32, 3
    options = dict(lsrk4=True)
    if scheme == "riemann_flux":
        options = dict(solver_config=FDSolverConfig(scheme=RIEMANN_FLUX, time_integrator=SSPRK33))
    chemistry_config, chemistry_params = cases.toy_chemistry(
        cases.HYDROGEN_HELIUM, cases.Frozen(), chemistry_step_target=1.0e30
    )
    config = cases.simulation_config(
        dimensionality=1, num_cells=cells, box_size=1.0, chemistry_config=chemistry_config, fixed_timestep=True,
        num_timesteps=steps, boundary_settings=BoundarySettings1D(REFLECTIVE_BOUNDARY, REFLECTIVE_BOUNDARY), **options,
    )  # fmt: skip
    registered_variables = get_registered_variables(config)
    rng = np.random.default_rng(3)
    density = rng.uniform(0.4, 1.0, cells)
    state = construct_primitive_state(
        config=config, registered_variables=registered_variables, density=jnp.asarray(density),
        velocity_x=jnp.asarray(rng.uniform(-1.0, 1.0, cells)),
        gas_pressure=jnp.asarray(rng.uniform(0.5, 1.5, cells)),
    )  # fmt: skip
    ionised, hydrogen = rng.uniform(0.0, 1.0, cells), rng.uniform(0.6, 0.8, cells)
    doubly = ionised * rng.uniform(0.0, 1.0, cells)
    per_mass = np.stack([
        hydrogen * (1.0 - ionised), hydrogen * ionised,
        0.1 * (1.0 - ionised), 0.1 * (ionised - doubly), 0.1 * doubly,
        hydrogen * ionised + 0.1 * (ionised - doubly) + 0.2 * doubly,
    ])  # fmt: skip
    state = state.at[registered_variables.chemistry_species_index :].set(jnp.asarray(per_mass * density[None]))
    config = finalize_config(config, state.shape)
    params = SimulationParams(t_end=steps * 0.1 / cells, gamma=cases.GAMMA, chemistry_params=chemistry_params)

    def final(ghost_layers):
        run_config = config._replace(num_ghost_cells=ghost_layers)
        return np.asarray(time_integration(jnp.array(state), run_config, params, registered_variables))

    required = final(config.num_ghost_cells)
    assert config.num_ghost_cells == 9 and np.isfinite(required).all()
    np.testing.assert_allclose(required, final(13), rtol=0.0, atol=ROUNDING)
    # five layers are enough for the gas of both schemes, not for the species
    (gas, species), (gas_few, species_few) = _split(required), _split(final(5))
    np.testing.assert_allclose(gas, gas_few, rtol=0.0, atol=ROUNDING)
    assert np.abs(species - species_few).max() > 1e-9


@pytest.mark.devices(4)
def test_sharded_with_ghost_cells():
    """The inflow run with the larger ghost region on a 2 x 2 split equals the run on one device."""
    _needs("diffrax")
    state, config, params, registered_variables = cases.boundary_problem("inflow")
    config = finalize_config(config, state.shape)
    sharding = _four_device_sharding()
    four = time_integration(jax.device_put(state, sharding), config, params, registered_variables, sharding=sharding)
    assert four.sharding.is_equivalent_to(sharding, 4)
    np.testing.assert_allclose(np.asarray(four), _boundary_run("inflow"), rtol=0.0, atol=ROUNDING)


# -------------------------------------------------------------
# ==================== against the fork =======================
# -------------------------------------------------------------


@pytest.fixture(scope="module")
def golden():
    return dict(np.load(GOLDEN))


@pytest.mark.parametrize("name", cases.BOUNDARY_CASES)
def test_four_layers_equal_main(golden, name):
    """With the fork's four ghost layers the port ends in the fork's state (bit for bit at the same number of
    threads): the layers are the only thing that differs in ``test_more_layers_against_main``."""
    _needs("diffrax")
    _assert_equal_to_rounding(_boundary_run(name, cases.MAIN_GHOST_LAYERS), golden[f"boundary/{name}"])


@pytest.mark.parametrize("name", cases.BOUNDARY_CASES)
def test_more_layers_against_main(golden, name):
    """With the layers the port sets the gas is the fork's; the species of the cells whose stencils reached the
    opposite edge of the fork's padded array differ (``BOUND_AGAINST_MAIN``)."""
    _needs("diffrax")
    (gas, species), (gas_main, species_main) = _split(_boundary_run(name)), _split(golden[f"boundary/{name}"])
    _assert_equal_to_rounding(gas, gas_main)
    difference = np.abs(species - species_main).max()
    assert 0.0 < difference < BOUND_AGAINST_MAIN[name], difference
