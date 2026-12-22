"""U4, a named difference of the port from our fork's main: the FUV gas columns count the cells of the box only.

The FUV radiation field of the cooling (model B) and of the chemistry sums the gas along z for the field of the disk's
star formation and for the slab attenuation. Our main summed the ghost cells of the padded grid too; the port leaves
them out (``astronomix/_modules/_cooling/_cooling.py``: ``gas_column_ghost_cells``, ``_gas_column``;
``port/PORT_SPEC.md`` D4). This change is ours, not upstream's (U1-U3 are).

``revert_fuv_column()`` puts main's rule back in the calling process, by replacing the one function every column goes
through. No option of a configuration and no switch of the driver leads here: a run uses it only if its process calls
this function before the first trace, as the old-vs-new harness (``run_short.py``) and
``pytests/port/test_fuv_gas_column.py`` do.
"""

import jax.numpy as jnp


def main_gas_column(density, column_spacing, num_ghost_cells=0):
    """The gas column of our main: the whole last axis, the ghost cells included (main's own expression)."""
    del num_ghost_cells
    return jnp.sum(density, axis=-1, keepdims=True) * column_spacing


def revert_fuv_column():
    """Replace the column of the imported library by main's (call before anything is traced)."""
    from astronomix._modules._cooling import _cooling

    if not hasattr(_cooling, "_gas_column"):
        raise RuntimeError(f"{_cooling.__file__} has no _gas_column: not a port with the box-only FUV column")
    _cooling._gas_column = main_gas_column
