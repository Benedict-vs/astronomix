"""U4, a named difference of the port from our fork's main: the FUV gas columns count the cells of the box only.

The FUV radiation field of the cooling (model B) and of the chemistry sums the gas along z for the field of the disk's
star formation and for the slab attenuation. Our main summed the ghost cells of the padded grid too; the port leaves
them out (``astronomix/_modules/_cooling/_cooling.py``: ``gas_column_ghost_cells``, ``_gas_column``;
``port/PORT_SPEC.md`` D4). This change is ours, not upstream's (U1-U3 are).

With it goes the way these sums are written: ``fixed_order_sum`` in place of ``jnp.sum``, for the column and for the
two sums in the driver's table of the optical depth (``cgols.py``: ``build_fuv_los_tau_table``). On the CPU the two
differ by rounding.

``revert_fuv_column()`` puts main's rule and main's sums back in the calling process, by replacing the one function
every column goes through and the one function of the sums. Call it before ``cgols.py`` is imported, which takes the
second by name. No option of a configuration and no switch of the driver leads here: a run uses it only if its process
calls this function before the first trace, as the old-vs-new harness (``run_short.py``) and
``pytests/port/test_fuv_gas_column.py`` do.
"""

import jax.numpy as jnp


def main_gas_column(density, column_spacing, num_ghost_cells=0):
    """The gas column of our main: the whole last axis, the ghost cells included (main's own expression)."""
    del num_ghost_cells
    return jnp.sum(density, axis=-1, keepdims=True) * column_spacing


def main_sum(values):
    """The sum over the last axis (kept with length 1) as our main writes it."""
    return jnp.sum(values, axis=-1, keepdims=True)


def revert_fuv_column():
    """Replace the column and the sum of the imported library by main's (call before anything is traced and before
    ``cgols.py`` is imported)."""
    from astronomix._modules._cooling import _cooling

    for name in ("_gas_column", "fixed_order_sum"):
        if not hasattr(_cooling, name):
            raise RuntimeError(f"{_cooling.__file__} has no {name}: not a port with the box-only FUV column")
    _cooling._gas_column = main_gas_column
    _cooling.fixed_order_sum = main_sum
