"""
Triton's rule for ``max`` and ``min`` in the interpreted stage kernel (``port/PORT_SPEC.md`` D13).

Pallas lowers ``max`` / ``min`` to Triton's ``maxnumf`` / ``minnumf``, which return the operand that is a number; the
native program and the interpreted kernel propagate NaN. With this rule in the interpreted kernel the CPU shows what
the kernel compiled for a GPU does with a value that is not a number (it reproduced the first GPU run).
"""

# general
import contextlib

# jax
import jax
import jax.numpy as jnp

# astronomix
import astronomix._finite_volume._stage_pallas as stage_pallas


@contextlib.contextmanager
def triton_max_min(active=True):
    """Inside the fused stage kernel, ``jnp.maximum`` and ``jnp.minimum`` that return the operand that is a number."""
    if not active:
        yield
        return
    build, maximum, minimum = stage_pallas._fv_stage_pallas_local, jnp.maximum, jnp.minimum

    def number_of(function):
        def evaluate(first, second):
            value = function(first, second)
            value = jnp.where(jnp.isnan(first), second, value)
            return jnp.where(jnp.isnan(second), first, value)

        return evaluate

    def patched_build(*args, **kwargs):
        jnp.maximum, jnp.minimum = number_of(maximum), number_of(minimum)
        try:
            return build(*args, **kwargs)
        finally:
            jnp.maximum, jnp.minimum = maximum, minimum

    stage_pallas._fv_stage_pallas_local = patched_build
    jax.clear_caches()
    try:
        yield
    finally:
        stage_pallas._fv_stage_pallas_local = build
        jax.clear_caches()
