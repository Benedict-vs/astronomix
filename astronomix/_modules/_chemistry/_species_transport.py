"""
Transport of the chemical species in the finite-difference solver.

The chemistry module carries the species as number densities ``n_i`` in a block
of the state (``registered_variables.chemistry_species_index``). The fork's
finite-volume solver moved them with a flux of their own (not ported: on the
port the chemistry runs with the finite-difference solver only, see
``port/PORT_SPEC.md`` D9). The finite-difference solver has no such flux: its WENO flux is characteristic-wise, and a species in
it would mean extending the eigenstructure in the native kernel and in the
Pallas kernels. The species are moved here instead, operator-split, with the
machinery that already moves the passive scalars of that solver
(``_fluid_equations/_passive_scalars.py``).

**What is moved.** Without reactions the abundance per unit mass of a species,

    X_i = n_i / rho,        dX_i/dt + v . grad X_i = 0,

is a label of the fluid parcel, which is what a passive scalar is. One step is:

1. ``X_i = n_i / rho`` with the density at the start of the step;
2. the ``X_i`` are advected with the flow at the start of the step, fifth-order
   WENO in space and SSP-RK3 in time, sub-cycled as the flow requires
   (:func:`advect_passive_scalars`). Every ``X_i`` obeys a maximum principle;
3. the hydro update of the step runs on the state without the species;
4. ``n_i = X_i rho`` with the density at the end of the step.

``_evolve_state_fd`` does steps 1-2 with :func:`split_off_chemical_species`
before everything else and step 4 with :func:`reattach_chemical_species` after
everything else, so the species stay the last block of the state.

The transport is not in flux form: the total number of a species in the box is
conserved to the accuracy of the scheme, not to round-off.

**Gas that a source adds.** The density of step 4 is the one after the sources
of the hydro step, so without more the gas that a mass source adds (a wind, a
feedback region) takes the composition of the cell it is added to
(``ChemistryConfig.source_composition == SOURCE_COMPOSITION_OF_THE_CELL``). That
is harmless for a short burst and wrong for a steady source. A cell that a
source keeps refilling while the flow carries its gas away has no inflow that
could dilute an error of its composition, and the advection amplifies one: the
fifth-order upwind value of a ratio at an outflow face lies between the cell and
its neighbours, so the outflow removes less than the cell's share of an excess,
and the copy of the cell's composition that the source adds keeps what is left.
On the flow of a CGOLS wind (300 pc injection sphere, 256 x 256 x 512 cells) an
error of the atoms per unit mass grew by 0.65 % per step, from round-off at the
start of the wind to 1e-2 after 35 Myr and to cells without any species after
45 Myr. With ``SOURCE_COMPOSITION_FIXED`` the added gas has a composition of its
own (:func:`mix_source_composition`), as ejecta do; the same error then decays,
by the fraction of the cell's mass the source adds per step. That removes the
fast growth, not all of it: the fifth-order advection is not monotone at an
extremum, and where a cell loses more gas than the source gives it (the edge of
the sphere, dense gas inside it) the frozen-flow test still shows 0.1 to 0.3 %
per step.

**A run of one composition.** If all the gas of a run, the gas of its sources
included, has the same element abundances, the atoms of every element and the
charge per unit mass are constants and need not be advected at all. With
``ChemistryConfig.uniform_composition`` the species are scaled onto these
constants after every advection (:func:`restore_uniform_composition`): an error
of the element abundances cannot build up by any mechanism, in any cell. This is
the setting for a galaxy of one metallicity; the advected totals above are for
runs with composition gradients.

**The conserved totals.** The atoms of an element per unit mass,
``A_e = sum_i a_ei X_i``, and the charge per unit mass, ``Q = sum_i q_i X_i``,
are labels of the parcel too, and no reaction changes them. A linear scheme
would keep them: the sum of the advected ``X_i`` would be the advected sum. WENO
is not linear. Each ``X_i`` gets its own nonlinear weights, so where three or
more species of an element have a front in the same cells (He, He+ and He++ at
the edge of hot gas) the atoms no longer add up, by a little every step and
always at the same place. (For two species the weights agree and the sum is
kept; that is why the simplest test does not show the problem.) Therefore
``A_e`` and ``Q`` are advected as further scalars, and afterwards

* the species of every element are scaled so that its atoms are the advected
  ``A_e`` again. This is exact when every species holds one element (H, He,
  C+, ...). A species of several elements (CO) couples the factors of its
  elements; the elements are then swept ``ELEMENT_SWEEPS`` times, and what is
  left of the mismatch is about 1/300 of what the advection made;
* the electrons take up the charge: ``X_E = sum_(i != E) q_i X_i - Q``.

The totals of gas of one composition stay exactly what they were, and a
gradient of the metallicity is moved like any other label. Nothing here assumes
that the species add up to the density. ``ChemistryConfig.conserve_elements_in_transport``
switches the restoration off; it needs the composition of the species
(``species_element_matrix``, ``species_charges``), which
``build_chemistry_from_network_file`` reads from their names.
"""

# general
import numpy as np

# jax
import jax.numpy as jnp

# astronomix constants
from astronomix.option_classes.simulation_config import FINITE_DIFFERENCE, GHOST_CELLS
from astronomix._modules._chemistry.chemistry_options import SOURCE_COMPOSITION_FIXED

# astronomix containers
from astronomix.data_classes.simulation_helper_data import HelperData
from astronomix.option_classes.simulation_config import SimulationConfig
from astronomix.option_classes.simulation_params import SimulationParams
from astronomix.variable_registry.registered_variables import RegisteredVariables

# astronomix functions
from astronomix._fluid_equations._passive_scalars import _fill_scalar_ghost_cells, advect_passive_scalars
from astronomix._modules._cgols_wind._cgols_wind import _cgols_wind_source
from astronomix._modules._explicit_sources import wind_source_active
from astronomix._modules._stellar_wind.stellar_wind import _wind_ei3D_source

#: Sweeps over the elements when a species holds several of them. One sweep
#: makes the atoms of the element swept last exact and reduces the mismatch of
#: the others by about a factor of four (measured on species of comparable
#: abundance, the worst case), so four sweeps leave about 1/300 of it.
ELEMENT_SWEEPS = 4


def _composition(chemistry_config):
    """The static composition of the species: ``(element_matrix, charges)`` as
    numpy arrays, each ``None`` where the configuration does not give it or the
    restoration is switched off."""
    if not chemistry_config.conserve_elements_in_transport:
        return None, None
    number_of_species = chemistry_config.number_of_chemical_species
    element_matrix = np.asarray(chemistry_config.species_element_matrix, dtype=np.int64)
    if element_matrix.size == 0:
        element_matrix = None
    elif element_matrix.shape[1] != number_of_species:
        raise ValueError(
            "ChemistryConfig.species_element_matrix has "
            f"{element_matrix.shape[1]} columns for {number_of_species} species."
        )
    charges = np.asarray(chemistry_config.species_charges, dtype=np.int64)
    electron = chemistry_config.electron_index
    if charges.size == 0 or electron < 0:
        # without an electron species there is nothing to take the charge up
        charges = None
    elif charges.shape[0] != number_of_species:
        raise ValueError(
            "ChemistryConfig.species_charges has "
            f"{charges.shape[0]} entries for {number_of_species} species."
        )
    return element_matrix, charges


def conserved_totals(abundances, chemistry_config):
    """
    The atoms of every element and the charge carried by the species.

    Args:
        abundances: The species, shape ``(num_species,) + grid``; number
            densities or abundances per unit mass.
        chemistry_config: The chemistry configuration (composition of the species).

    Returns:
        ``(element_totals, charge_total)``: the atoms of every element, shape
        ``(num_elements,) + grid``, and the charge, shape ``grid``, in the units
        of ``abundances``; each ``None`` where the composition is not known.
    """
    element_matrix, charges = _composition(chemistry_config)
    element_totals = None
    charge_total = None
    if element_matrix is not None:
        element_totals = jnp.tensordot(
            jnp.asarray(element_matrix, dtype=abundances.dtype), abundances, axes=1
        )
    if charges is not None:
        charge_total = jnp.tensordot(
            jnp.asarray(charges, dtype=abundances.dtype), abundances, axes=1
        )
    return element_totals, charge_total


def restore_conserved_totals(abundances, element_totals, charge_total, chemistry_config):
    """
    Scale the species so that they carry the given atoms and charge.

    Elements: the species of an element are multiplied by the factor that makes
    its atoms the target (iterative proportional fitting; it keeps every species
    non-negative and a species that is zero stays zero). For species of one
    element each, one sweep over the elements is exact. A species of several
    elements couples the factors; the elements are then swept
    ``ELEMENT_SWEEPS`` times, after which the element swept last is exact and
    the others are close. An element with no atoms in a cell is left alone.
    Charge: the electrons are set to what the other species and the target
    leave, not below zero.

    Args:
        abundances: The species, shape ``(num_species,) + grid``.
        element_totals: The target atoms of every element, shape
            ``(num_elements,) + grid``, or ``None``.
        charge_total: The target charge, shape ``grid``, or ``None``.
        chemistry_config: The chemistry configuration (composition of the species).

    Returns:
        The species with the totals restored, same shape as ``abundances``.
    """
    element_matrix, charges = _composition(chemistry_config)
    grid_axes = (1,) * (abundances.ndim - 1)

    if element_matrix is not None and element_totals is not None:
        several_elements = bool(np.any(np.count_nonzero(element_matrix, axis=0) > 1))
        for _ in range(ELEMENT_SWEEPS if several_elements else 1):
            for element, atoms in enumerate(element_matrix):
                if not np.any(atoms > 0):
                    continue
                carried = jnp.tensordot(
                    jnp.asarray(atoms, dtype=abundances.dtype), abundances, axes=1
                )
                factor = jnp.where(
                    carried > 0.0,
                    element_totals[element] / jnp.where(carried > 0.0, carried, 1.0),
                    1.0,
                )
                has_element = jnp.asarray(atoms > 0).reshape((-1,) + grid_axes)
                abundances = jnp.where(has_element, abundances * factor[None, ...], abundances)

    if charges is not None and charge_total is not None:
        electron = chemistry_config.electron_index
        other_charges = charges.copy()
        other_charges[electron] = 0
        ions = jnp.tensordot(
            jnp.asarray(other_charges, dtype=abundances.dtype), abundances, axes=1
        )
        # Q = ions + q_E X_E with q_E = -1 for the electron
        electrons = (charge_total - ions) / float(charges[electron])
        abundances = abundances.at[electron].set(jnp.maximum(electrons, 0.0))

    return abundances


def _seed_absent_elements(abundances, element_totals, seed, element_matrix):
    """Add ``seed`` (shape of ``abundances``) to the species of every element of which a cell holds no atom: such
    species cannot be scaled onto a target, they are all zero."""
    element_absent = (element_totals <= 0.0).astype(abundances.dtype)
    of_an_absent_element = (
        jnp.tensordot(jnp.asarray(element_matrix > 0, dtype=abundances.dtype).T, element_absent, axes=1) > 0.0
    )
    return jnp.where(of_an_absent_element, abundances + seed, abundances)


def restore_uniform_composition(abundances, reference_abundances, chemistry_config):
    """
    Scale the species so that every cell carries the atoms and the charge per unit mass of
    ``reference_abundances`` (``ChemistryConfig.uniform_composition``): the species of every element by one
    factor per cell, so the ionisation and molecular state of the cell is kept, and the electrons to the charge.
    In a cell that holds none of an element its atoms arrive as the species of the reference.

    Args:
        abundances: The species per unit mass, shape ``(num_species,) + grid``.
        reference_abundances: The composition of the run per unit mass, shape ``(num_species,)``.
        chemistry_config: The chemistry configuration (composition of the species).

    Returns:
        The species per unit mass with the element abundances of the reference.
    """
    element_matrix, charges = _composition(chemistry_config)
    if element_matrix is None:
        raise ValueError(
            "ChemistryConfig.uniform_composition needs the composition of the species (species_element_matrix, "
            "species_charges) and conserve_elements_in_transport."
        )
    reference = jnp.asarray(reference_abundances, dtype=abundances.dtype)
    if reference.shape != (abundances.shape[0],):
        raise ValueError(
            f"ChemistryParams.source_abundances has the shape {reference.shape}; the state carries "
            f"{abundances.shape[0]} species."
        )
    grid_axes = (1,) * (abundances.ndim - 1)
    elements = jnp.asarray(element_matrix, dtype=abundances.dtype)
    targets = jnp.broadcast_to(
        (elements @ reference).reshape((-1,) + grid_axes), (elements.shape[0],) + abundances.shape[1:]
    )
    element_totals, _ = conserved_totals(abundances, chemistry_config)
    seeded = _seed_absent_elements(
        abundances, element_totals, jnp.broadcast_to(reference.reshape((-1,) + grid_axes), abundances.shape), element_matrix
    )
    target_charge = None
    if charges is not None:
        target_charge = jnp.broadcast_to(
            jnp.dot(jnp.asarray(charges, dtype=abundances.dtype), reference), abundances.shape[1:]
        )
    return restore_conserved_totals(seeded, targets, target_charge, chemistry_config)


def advect_chemical_species(
    species,
    primitive_state,
    dt,
    config: SimulationConfig,
    registered_variables: RegisteredVariables,
    reference_abundances=None,
):
    """
    Advect the chemical species over one hydro step (steps 1 and 2 of the module
    docstring, and the restoration of the conserved totals).

    Args:
        species: The species block at the start of the step, number densities
            of shape ``(num_species,) + grid``.
        primitive_state: The primitive state at the start of the step without
            the species block; its density and velocity are the advecting flow.
        dt: The hydro time step.
        config: The simulation configuration.
        registered_variables: The registered variables of ``primitive_state``.
        reference_abundances: With ``ChemistryConfig.uniform_composition`` the
            composition of the run per unit mass, shape ``(num_species,)``
            (``ChemistryParams.source_abundances``).

    Returns:
        The advected abundances per unit mass ``X_i``, same shape as
        ``species``. The caller multiplies them by the density at the end of the
        step (:func:`species_from_abundances`).
    """
    chemistry_config = config.chemistry_config
    number_of_species = species.shape[0]
    uniform = chemistry_config.uniform_composition
    if uniform and reference_abundances is None:
        raise ValueError(
            "ChemistryConfig.uniform_composition needs the composition of the run, ChemistryParams.source_abundances."
        )

    density = primitive_state[registered_variables.density_index]
    # The hydro keeps the density positive; the floor only keeps the quotient
    # finite in a cell that broke that.
    abundances = species / jnp.maximum(density, jnp.finfo(density.dtype).tiny)[None, ...]

    # The conserved totals ride along as further scalars, unless they are the
    # constants of a run of one composition.
    element_totals, charge_total = (None, None) if uniform else conserved_totals(abundances, chemistry_config)
    scalars = [abundances]
    bounds = [(0.0, float("inf"))] * number_of_species
    number_of_elements = 0
    if element_totals is not None:
        number_of_elements = element_totals.shape[0]
        scalars.append(element_totals)
        bounds += [(0.0, float("inf"))] * number_of_elements
    if charge_total is not None:
        scalars.append(charge_total[None, ...])
        bounds.append(None)  # a charge has either sign
    scalars = jnp.concatenate(scalars, axis=0) if len(scalars) > 1 else abundances

    # The advection of the passive scalars reads the bounds of its stack from the
    # configuration; here the stack is the species and their totals, each
    # non-negative.
    advection_config = config._replace(
        passive_scalar_config=config.passive_scalar_config._replace(bounds=tuple(bounds)),
    )
    advected = advect_passive_scalars(
        scalars,
        primitive_state,
        dt,
        config.grid_spacing,
        advection_config,
        registered_variables,
    )

    abundances = advected[:number_of_species]
    if element_totals is not None:
        element_totals = advected[number_of_species : number_of_species + number_of_elements]
    if charge_total is not None:
        charge_total = advected[number_of_species + number_of_elements]
    if uniform:
        return restore_uniform_composition(abundances, reference_abundances, chemistry_config)
    return restore_conserved_totals(abundances, element_totals, charge_total, chemistry_config)


def mix_source_composition(abundances, density, added_density, source_abundances, chemistry_config):
    """
    Give the gas that the mass sources added within the step its own composition.

    ``abundances`` are those of the gas that was advected, per unit mass. Of the
    density at the end of the step the fraction ``f = added_density / density``
    is gas from the sources, with the atoms per unit mass of
    ``source_abundances``. The atoms of every element and the charge per unit
    mass of the cell become the mass-weighted mean,

        A_e <- (1 - f) A_e + f A_e(source),        Q <- (1 - f) Q + f Q(source),

    and the species of every element are scaled to it
    (:func:`restore_conserved_totals`): the added gas arrives in the ionisation
    and molecular state of the cell, element by element, so a cell of the
    source's own composition is left as it is (to round-off), and what the
    source changes is the element abundances. Only in a cell that holds none of
    an element do its atoms arrive as the species of ``source_abundances``.
    Without the composition of the species (``species_element_matrix``), or with
    ``conserve_elements_in_transport`` off, the species themselves are mixed,
    ``X_i <- (1 - f) X_i + f X_i(source)``.

    Cells to which no source added mass are returned bit for bit.

    Args:
        abundances: The advected species per unit mass, shape
            ``(num_species,) + grid``.
        density: The density at the end of the step, shape ``grid``.
        added_density: The density the mass sources added within the step,
            shape ``grid`` (``_density_added_by_sources``).
        source_abundances: The species of the added gas per unit mass, shape
            ``(num_species,)`` (``ChemistryParams.source_abundances``).
        chemistry_config: The chemistry configuration (composition of the species).

    Returns:
        The species per unit mass of the gas of the cell, same shape as
        ``abundances``.
    """
    element_matrix, charges = _composition(chemistry_config)
    grid_axes = (1,) * (abundances.ndim - 1)
    fraction = jnp.clip(
        added_density / jnp.maximum(density, jnp.finfo(density.dtype).tiny), 0.0, 1.0
    )
    source = jnp.asarray(source_abundances, dtype=abundances.dtype)
    if source.shape != (abundances.shape[0],):
        raise ValueError(
            f"ChemistryParams.source_abundances has the shape {source.shape}; the state carries "
            f"{abundances.shape[0]} species."
        )
    source_on_grid = source.reshape((-1,) + grid_axes)

    if element_matrix is None:
        mixed = (1.0 - fraction)[None, ...] * abundances + fraction[None, ...] * source_on_grid
    else:
        elements = jnp.asarray(element_matrix, dtype=abundances.dtype)
        element_totals, charge_total = conserved_totals(abundances, chemistry_config)
        source_totals = (elements @ source).reshape((-1,) + grid_axes)
        target_totals = (1.0 - fraction)[None, ...] * element_totals + fraction[None, ...] * source_totals
        # The species of an element the cell does not hold cannot be scaled to
        # its target; there the atoms arrive as the species of the source.
        seeded = _seed_absent_elements(
            abundances, element_totals, fraction[None, ...] * source_on_grid, element_matrix
        )
        target_charge = None
        if charges is not None and charge_total is not None:
            source_charge = jnp.dot(jnp.asarray(charges, dtype=abundances.dtype), source)
            target_charge = (1.0 - fraction) * charge_total + fraction * source_charge
        mixed = restore_conserved_totals(seeded, target_totals, target_charge, chemistry_config)

    return jnp.where((fraction > 0.0)[None, ...], mixed, abundances)


def species_from_abundances(abundances, density):
    """The number densities ``n_i = X_i rho`` (step 4 of the module docstring)."""
    return abundances * density[None, ...]


def _density_added_by_sources(
    state,
    dt,
    config: SimulationConfig,
    params: SimulationParams,
    helper_data: HelperData,
    registered_variables: RegisteredVariables,
):
    """
    The density that the mass sources of the finite-difference solver add over
    one step ``dt``: the stellar wind (where it is a source of the stages) and
    the CGOLS wind. Their mass rates depend on the position and the time only,
    and every stage reads the time at the start of the step
    (``params.step_start_time``), so over the stages of a step they add exactly
    this.

    It is what the species transport needs to give the added gas a composition
    of its own (``ChemistryConfig.source_composition``).

    Args:
        state: A state whose density row is the density (primitive or
            conserved; the other rows only enter rows of the sources that are
            not read here).
        dt: The time step.
        config: The simulation configuration.
        params: The simulation parameters (``step_start_time``: the time at
            the start of the step).
        helper_data: The helper data.
        registered_variables: The registered variables of ``state``.

    Returns:
        The added density, shape of the grid.
    """
    density_index = registered_variables.density_index
    added = jnp.zeros_like(state[density_index])
    if config.solver_mode != FINITE_DIFFERENCE:
        return added
    if wind_source_active(config):
        added = added + _wind_ei3D_source(
            params.wind_params,
            state,
            dt,
            config,
            helper_data,
            config.wind_config.num_injection_cells,
            registered_variables,
        )[density_index]
    if config.cgols_wind_config.cgols_wind:
        added = added + _cgols_wind_source(
            params.cgols_wind_params,
            state,
            dt,
            params.step_start_time,
            config,
            helper_data,
            registered_variables,
        )[density_index]
    return added


def split_off_chemical_species(
    primitive_state,
    dt,
    config: SimulationConfig,
    params: SimulationParams,
    helper_data: HelperData,
    registered_variables: RegisteredVariables,
):
    """
    Split the block of the chemical species off the end of the finite-difference state and advect it with the flow
    at the start of the step (steps 1 and 2 of the module docstring), so that the rest of the step sees the layout
    without it.

    Args:
        primitive_state: The primitive state at the start of the step, species included (the last block).
        dt: The time step.
        config: The simulation configuration.
        params: The simulation parameters.
        helper_data: The helper data.
        registered_variables: The registered variables of the full state.

    Returns:
        ``(primitive_state, transported, registered_variables)``: the state without the species, the pair
        ``(abundances, source_density)`` for :func:`reattach_chemical_species` (the advected abundances per unit
        mass, and the density the mass sources add within the step or ``None``), and the registered variables of
        the state without the species.
    """
    chemistry_species_index = registered_variables.chemistry_species_index
    chemical_species = primitive_state[chemistry_species_index:]
    primitive_state = primitive_state[:chemistry_species_index]
    registered_variables = registered_variables._replace(
        num_vars=chemistry_species_index,
        chemistry_species_index=-1,
        num_chemical_species=0,
        chemistry_species_active=False,
    )
    abundances = advect_chemical_species(
        chemical_species,
        primitive_state,
        dt,
        config,
        registered_variables,
        reference_abundances=params.chemistry_params.source_abundances,
    )
    # The density the mass sources add within this step, for the composition of
    # that gas (see the reattachment). In a run of one composition the added gas
    # has that of its cell, which is it.
    source_density = None
    if (
        config.chemistry_config.source_composition == SOURCE_COMPOSITION_FIXED
        and not config.chemistry_config.uniform_composition
    ):
        if params.chemistry_params.source_abundances is None:
            raise ValueError(
                "ChemistryConfig.source_composition == SOURCE_COMPOSITION_FIXED needs the composition "
                "of the added gas, ChemistryParams.source_abundances."
            )
        source_density = _density_added_by_sources(
            primitive_state,
            dt,
            config,
            params,
            helper_data,
            registered_variables,
        )
    return primitive_state, (abundances, source_density), registered_variables


def reattach_chemical_species(
    primitive_state,
    transported,
    config: SimulationConfig,
    params: SimulationParams,
    registered_variables: RegisteredVariables,
):
    """
    Number densities again, with the density of the updated state (step 4 of the module docstring), attached as
    the last block of the state. Gas that a source term added within the step takes the composition of its cell,
    or (``ChemistryConfig.source_composition``) one of its own: a steady source must not copy the cell.

    Args:
        primitive_state: The primitive state after the solver step, without the species.
        transported: The pair returned by :func:`split_off_chemical_species`.
        config: The simulation configuration.
        params: The simulation parameters.
        registered_variables: The registered variables of ``primitive_state``.

    Returns:
        The full primitive state.
    """
    abundances, source_density = transported
    density = primitive_state[registered_variables.density_index]
    if source_density is not None:
        abundances = mix_source_composition(
            abundances,
            density,
            source_density,
            params.chemistry_params.source_abundances,
            config.chemistry_config,
        )
    if config.boundary_handling == GHOST_CELLS:
        abundances = _fill_scalar_ghost_cells(abundances, config)
    return jnp.concatenate([primitive_state, species_from_abundances(abundances, density)], axis=0)
