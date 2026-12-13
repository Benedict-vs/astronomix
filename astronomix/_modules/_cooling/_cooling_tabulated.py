"""
Tabulated exact integration of cooling with heating
(``CoolingConfig.cooling_method = TABULATED_EXACT_COOLING``).

Port skeleton (task C1): only the parameter container, which ``cooling_options.py`` imports for the default of
``CoolingParams.tabulated_cooling``. The integrator itself (``build_tabulated_cooling``,
``update_temperature_tabulated``) arrives with the cooling task, which replaces this file by the full module.
"""

# typing
from typing import NamedTuple

# jax
import jax.numpy as jnp


class TabulatedCoolingParams(NamedTuple):
    """Tables of the tabulated exact cooling integrator (see the module docstring).

    Built by :func:`build_tabulated_cooling`; the defaults are placeholders.
    """

    #: Temperature nodes (rescaled temperature, ascending), shape (N_T,).
    temperature_nodes: jnp.ndarray = jnp.ones((2,))
    #: log10 of the first node and the (uniform) log10 spacing of the nodes.
    log10_T_first: float = 0.0
    log10_T_spacing: float = 1.0
    #: log10 of the first psi row and the log10 spacing of the rows.
    log10_psi_first: float = 0.0
    log10_psi_spacing: float = 1.0
    #: Net rate g = psi f - Lambda at the nodes, shape (N_psi, N_T).
    net_rate: jnp.ndarray = jnp.zeros((2, 2))
    #: Cumulative crossing time Y of the bins without a sign change, as the
    #: leading and the trailing float32 of the float64 value, (N_psi, N_T).
    crossing_time_high: jnp.ndarray = jnp.zeros((2, 2))
    crossing_time_low: jnp.ndarray = jnp.zeros((2, 2))
    #: For node c: the lowest bin with a sign change at or above c (N_T - 1 if
    #: none) and the highest one below c (-1 if none), shape (N_psi, N_T).
    next_root_bin_above: jnp.ndarray = jnp.zeros((2, 2), dtype=jnp.int32)
    previous_root_bin_below: jnp.ndarray = jnp.zeros((2, 2), dtype=jnp.int32)
