"""
The optional packages of the chemistry tests.

The reactions need diffrax, the per-cell kernel also gradsolve and warp-lang. The default environment of the
repository has none of them, so most chemistry tests skip there: a merge gate has to run them with an environment that
has all three (``port/PORT_SPEC.md``, section 5, names it).
"""

# general
import importlib

# testing
import pytest

# jax
import jax

#: The packages of the reaction tests by import name, with the name to install where it differs.
PACKAGES = {"diffrax": "diffrax", "gradsolve": "gradsolve", "warp": "warp-lang"}


def _missing_packages():
    """The packages that cannot be imported. gradsolve switches ``jax_enable_x64`` on for the whole process when it is
    imported: the precision is put back, so that the test modules in 32-bit floats that run in the same process keep
    theirs. This runs once, when the tests are collected, outside the ``jax.enable_x64`` of a test module."""
    enable_x64 = jax.config.jax_enable_x64
    missing = set()
    for module in PACKAGES:
        try:
            importlib.import_module(module)
        except ImportError:
            missing.add(module)
    jax.config.update("jax_enable_x64", enable_x64)
    return missing


_MISSING = _missing_packages()


def needs(*modules):
    """Skip the test (or, at the top of a file, the whole module) unless every one of ``modules`` (names of
    ``PACKAGES``) can be imported; the reason names all that are missing."""
    missing = [PACKAGES[module] for module in modules if module in _MISSING]
    if missing:
        pytest.skip(
            f"missing package{'s' if len(missing) > 1 else ''}: {', '.join(missing)} (run the chemistry tests with the "
            "chemistry environment, port/PORT_SPEC.md section 5)",
            allow_module_level=True,
        )
