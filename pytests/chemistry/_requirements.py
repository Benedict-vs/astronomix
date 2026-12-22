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

#: The packages of the reaction tests by import name, with the name to install where it differs.
PACKAGES = {"diffrax": "diffrax", "gradsolve": "gradsolve", "warp": "warp-lang"}


def needs(*modules):
    """Skip the test (or, at the top of a file, the whole module) unless every one of ``modules`` can be imported;
    the reason names all that are missing."""
    missing = []
    for module in modules:
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(PACKAGES.get(module, module))
    if missing:
        pytest.skip(
            f"missing package{'s' if len(missing) > 1 else ''}: {', '.join(missing)} (run the chemistry tests with the "
            "chemistry environment, port/PORT_SPEC.md section 5)",
            allow_module_level=True,
        )
