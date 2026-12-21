"""
Write the golden results of the emission helpers (``astronomix/analysis_helpers/emission.py``, ``port/PORT_SPEC.md``
D11, task M4), computed with the FORK's library: every public function of the module on fixed inputs, in float32
(the precision of the in-situ maps) and float64.

- the constants of the module (numbers, element lists, map units; table paths by file name);
- ``emission_conversions`` and ``ki02_ionisation_table`` for the CGOLS code units;
- the CGOLS recipe (``cgols_xray_window``, ``cgols_xray_emissivity``), H-alpha (``halpha_window``,
  ``halpha_emissivity``), the emission measure and ``vertical_mask`` over a temperature-density grid;
- for every band table the scripts load (0.3-2 keV energy; 0.3-1 keV energy and photons behind each tabulated
  absorbing column, 4e20 cm^-2 the one of the M82 comparison): the loaded table, ``table_log10_temperature``,
  ``metal_abundance_weights``, ``combined_log10_emissivity``, ``band_emissivity_coefficient``,
  ``atomdb_xray_emissivity`` and ``_interpolate_uniform_grid`` (which two cooling-length scripts call);
- ``emission_maps`` on a small random state (eager and under ``jax.jit``): the default settings, a disk mask with
  another window, the other projection order and the AG89 set, the KI02 ionisation table, the gas of a network, and
  the 0.3-1 keV photon table; ``line_of_sight_integral``, ``luminosity_from_map`` and ``minor_axis_profile`` on its
  maps.

Run with the fork's main checkout first on the path, on the CPU, without writing byte code into the checkout, from
a scratch directory:

    JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/export/home/bschuber/astronomix \\
        python pytests/port/make_golden_emission.py OUTPUT.npz

and copy ``OUTPUT.npz`` to ``pytests/port/golden/emission_main.npz``. The results carry the commit of the library
(``meta/...``); ``test_emission_golden.py`` compares the port with them. The evaluation below uses only names that
both libraries share, and the test calls it with the port's library.
"""

# general
import os
import subprocess
import sys

# four CPU devices, before JAX starts (the test session splits the CPU the same way)
if __name__ == "__main__":
    os.environ["XLA_FLAGS"] = " ".join(
        ["--xla_force_host_platform_device_count=4", os.environ.get("XLA_FLAGS", "")]
    ).strip()

# jax
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

# numerics
import numpy as np  # noqa: E402

# units and constants
import astropy.constants as const  # noqa: E402
from astropy import units as u  # noqa: E402

#: The band tables the scripts load: (band key, photons, absorbing column [cm^-2]).
TABLE_CASES = (
    ("0.3-2", False, 0.0),
    ("0.3-1", False, 0.0),
    ("0.3-1", True, 0.0),
    ("0.3-1", True, 4e20),
    ("0.3-1", True, 1e21),
    ("0.3-1", True, 2e21),
    ("0.3-1", True, 4e21),
)

#: The shape of the state of the map cases and its cell size [code length].
MAP_SHAPE = (6, 5, 8)
CELL_SIZE = 0.05


def _code_units():
    from astronomix import CodeUnits

    return CodeUnits(1 * u.kiloparsec, 1e6 * u.M_sun, 100 * u.km / u.s)


def _window_edges_kelvin():
    """The CGOLS window edges (3/2) k_B T = 0.3, 2.0 keV and the H-alpha window, written out independently."""
    kelvin_per_kev = (1 * u.keV / const.k_B).to(u.K).value
    return np.array([0.3 * kelvin_per_kev / 1.5, 2.0 * kelvin_per_kev / 1.5, 5.0e3, 5.0e4])


def temperature_grid():
    """Temperatures [K]: 0, 1, a log grid 1e2-3e9 K (beyond both table ends) and the window edges with neighbours."""
    edges = _window_edges_kelvin()
    neighbours = np.concatenate([np.nextafter(edges, 0.0), edges, np.nextafter(edges, np.inf)])
    return np.concatenate([[0.0, 1.0], np.geomspace(1e2, 3e9, 76), neighbours])


def density_grid():
    """Number densities [cm^-3] 1e-6-1e2."""
    return np.geomspace(1e-6, 1e2, 9)


def map_state():
    """Density and pressure [code units] of the map cases (temperatures 1e3-3e9 K at mu = 0.6), the cell-centre z
    and the gas of a network (temperature, n, n_e, n_H, n_HII in cgs)."""
    rng = np.random.default_rng(20261221)
    density = 10.0 ** rng.uniform(-4.0, 1.0, MAP_SHAPE)
    temperature = 10.0 ** rng.uniform(3.0, 9.5, MAP_SHAPE)
    kelvin_per_code_specific_energy = (0.6 * const.m_p / const.k_B * (100 * u.km / u.s) ** 2).to(u.K).value
    pressure = density * temperature / kelvin_per_code_specific_energy
    vertical = ((np.arange(MAP_SHAPE[2]) - MAP_SHAPE[2] / 2 + 0.5) * CELL_SIZE)[None, None, :]
    hydrogen = 10.0 ** rng.uniform(-4.0, 1.0, MAP_SHAPE)
    ionised = hydrogen * rng.uniform(0.0, 1.0, MAP_SHAPE)
    electrons = ionised * 1.2
    gas = (10.0 ** rng.uniform(3.0, 9.0, MAP_SHAPE), 2.3 * hydrogen, electrons, hydrogen, ionised)
    return density, pressure, vertical, gas


def _put(results, key, value):
    results[key] = np.asarray(value)


def constants(emission):
    """The module constants: numbers as arrays; dicts, tuples and strings as their repr; table paths by file name."""
    results = {}
    for name in sorted(vars(emission)):
        if not name.isupper():
            continue
        value = getattr(emission, name)
        if name == "DEFAULT_XRAY_TABLE_PATH":
            value = os.path.basename(value)
        elif name == "XRAY_TABLE_PATHS":
            value = {band: os.path.basename(path) for band, path in value.items()}
        if isinstance(value, (int, float)):
            _put(results, f"const/{name}", value)
        else:
            _put(results, f"const/{name}", repr(value))
    return results


def host_results(emission):
    """The host-side (numpy) results: conversions, the ionisation table, the band tables and their mixtures."""
    results = {}
    code_units = _code_units()
    for mu in (0.6, 1.27):
        for field, value in emission.emission_conversions(code_units, mean_molecular_weight=mu)._asdict().items():
            _put(results, f"conversions/mu{mu}/{field}", value)
    for field, value in emission.ki02_ionisation_table(code_units)._asdict().items():
        _put(results, f"ionisation/{field}", value)
    for band, photons, column in TABLE_CASES:
        prefix = f"table/{band}/photons{int(photons)}/column{column:g}"
        table = emission.load_xray_emissivity_table(emission.XRAY_TABLE_PATHS[band], photons, column)
        for field, value in table._asdict().items():
            _put(results, f"{prefix}/{field}", value)
        _put(results, f"{prefix}/table_log10_temperature", emission.table_log10_temperature(table))
        weights = {
            "solar_A09": emission.metal_abundance_weights(table),
            "solar_AG89": emission.metal_abundance_weights(table, reference="AG89"),
            "lopez_A09": emission.metal_abundance_weights(table, emission.LOPEZ2020_M82_WIND_ABUNDANCES, "A09"),
            "fe_half_AG89": emission.metal_abundance_weights(table, {"Fe": 0.5, "O": 2.0}, "AG89"),
        }
        for name, value in weights.items():
            _put(results, f"{prefix}/weights/{name}", value)
            for hhe in (False, True):
                _put(
                    results,
                    f"{prefix}/combined/{name}/hhe{int(hhe)}",
                    emission.combined_log10_emissivity(table, value, include_hydrogen_helium=hhe),
                )
        _put(results, f"{prefix}/combined/scalar0.3", emission.combined_log10_emissivity(table, 0.3))
    return results


def kernel_results(emission, dtype):
    """The traced kernels over the temperature-density grid and the band tables, in ``dtype``."""
    results = {}
    tag = jnp.dtype(dtype).name
    temperature_1d = temperature_grid()
    density_1d = density_grid()
    temperature = jnp.asarray(temperature_1d[None, :] * np.ones_like(density_1d)[:, None], dtype=dtype)
    density = jnp.asarray(density_1d[:, None] * np.ones_like(temperature_1d)[None, :], dtype=dtype)
    electrons = density * 1.2
    vertical = jnp.asarray(np.linspace(-0.3, 0.3, 13), dtype=dtype)

    _put(results, f"{tag}/cgols_xray_window", emission.cgols_xray_window(temperature))
    _put(results, f"{tag}/cgols_xray_emissivity", emission.cgols_xray_emissivity(density, temperature))
    _put(results, f"{tag}/cgols_xray_emissivity_unit1e-20", emission.cgols_xray_emissivity(density, temperature, 1e-20))
    _put(results, f"{tag}/halpha_window", emission.halpha_window(temperature))
    _put(results, f"{tag}/halpha_window_other", emission.halpha_window(temperature, (4e3, 2e4)))
    _put(results, f"{tag}/halpha_emissivity", emission.halpha_emissivity(electrons, density, temperature))
    _put(
        results,
        f"{tag}/halpha_emissivity_other",
        emission.halpha_emissivity(electrons, density, temperature, (4e3, 2e4), 1e-35),
    )
    _put(results, f"{tag}/emission_measure_integrand", emission.emission_measure_integrand(electrons, density, temperature))
    _put(
        results,
        f"{tag}/emission_measure_integrand_other",
        emission.emission_measure_integrand(electrons, density, temperature, (4e3, 2e4)),
    )
    _put(results, f"{tag}/vertical_mask_none", emission.vertical_mask(vertical, None))
    _put(results, f"{tag}/vertical_mask_0.1", emission.vertical_mask(vertical, 0.1))
    _put(results, f"{tag}/line_of_sight_integral", emission.line_of_sight_integral(density, 1, 3.5e20))

    for band, photons, column in TABLE_CASES:
        prefix = f"{tag}/{band}/photons{int(photons)}/column{column:g}"
        table = emission.load_xray_emissivity_table(emission.XRAY_TABLE_PATHS[band], photons, column)
        grids = {
            "hhe": table.log10_emissivity_hydrogen_helium,
            "lopez": emission.combined_log10_emissivity(
                table, emission.metal_abundance_weights(table, emission.LOPEZ2020_M82_WIND_ABUNDANCES, "A09")
            ),
        }
        for name, grid in grids.items():
            _put(
                results,
                f"{prefix}/band_emissivity_coefficient/{name}",
                emission.band_emissivity_coefficient(temperature, table, grid),
            )
            _put(
                results,
                f"{prefix}/atomdb_xray_emissivity/{name}",
                emission.atomdb_xray_emissivity(electrons, density, temperature, table, grid),
            )
        _put(
            results,
            f"{prefix}/band_emissivity_coefficient/hhe_unit1e-25",
            emission.band_emissivity_coefficient(temperature, table, grids["hhe"], 1e-25),
        )
        _put(
            results,
            f"{prefix}/interpolate_uniform_grid",
            emission._interpolate_uniform_grid(
                jnp.log10(jnp.maximum(temperature, 1.0)),
                table.log10_temperature_start,
                table.log10_temperature_step,
                grids["lopez"],
            ),
        )
    return results


def map_results(emission, dtype):
    """``emission_maps`` (eager and jitted) on the small state, and the host reductions of its maps, in ``dtype``."""
    results = {}
    tag = jnp.dtype(dtype).name
    code_units = _code_units()
    conversions = emission.emission_conversions(code_units)
    density_np, pressure_np, vertical_np, gas_np = map_state()
    density = jnp.asarray(density_np, dtype=dtype)
    pressure = jnp.asarray(pressure_np, dtype=dtype)
    vertical = jnp.asarray(vertical_np, dtype=dtype)
    gas = emission.EmissionGas(*(jnp.asarray(field, dtype=dtype) for field in gas_np))
    table = emission.load_xray_emissivity_table()
    photon_table = emission.load_xray_emissivity_table(emission.XRAY_TABLE_PATHS["0.3-1"], True, 4e20)
    ionisation = emission.ki02_ionisation_table(code_units)
    other_settings = emission.EmissionMapSettings(
        halpha_temperature_window=(4e3, 2e4),
        halpha_disk_mask_half_height=0.1,
        projection_axes=(0, 1),
        solar_abundance_set="AG89",
    )
    cases = {
        "default": dict(table=table),
        "other_settings": dict(table=table, settings=other_settings, vertical_coordinate=vertical),
        "ki02_ionisation": dict(table=table, ionisation=ionisation),
        "network_gas": dict(table=table, gas=gas),
        "photons_0.3-1_nh4e20": dict(table=photon_table),
    }
    for case, kwargs in cases.items():
        def maps_of(rho, p, kwargs=kwargs):
            return emission.emission_maps(rho, p, conversions, cell_size_code=CELL_SIZE, **kwargs)

        eager = maps_of(density, pressure)
        jitted = jax.jit(maps_of)(density, pressure)
        for key in sorted(eager):
            _put(results, f"{tag}/maps/{case}/eager/{key}", eager[key])
            _put(results, f"{tag}/maps/{case}/jit/{key}", jitted[key])
        pixel_area_cm2 = (CELL_SIZE * conversions.centimeters_per_code_length) ** 2
        for key in sorted(eager):
            name = key.rsplit("_", 1)[0]
            _put(
                results,
                f"{tag}/luminosity/{case}/{key}",
                emission.luminosity_from_map(eager[key], pixel_area_cm2, name),
            )
        horizontal = (np.arange(MAP_SHAPE[0]) - MAP_SHAPE[0] / 2 + 0.5) * CELL_SIZE
        vertical_centres = vertical_np.ravel()
        for key in ("xray_cgols_xz", "halpha_xz"):
            if key not in eager:
                continue
            for half_width, bin_width in ((0.1, 0.05), (0.2, 0.08)):
                centres, north, south = emission.minor_axis_profile(
                    eager[key], horizontal, vertical_centres, half_width, bin_width
                )
                prefix = f"{tag}/minor_axis/{case}/{key}/{half_width}_{bin_width}"
                _put(results, f"{prefix}/centres", centres)
                _put(results, f"{prefix}/north", north)
                _put(results, f"{prefix}/south", south)
    return results


def public_names(emission):
    """The public functions and classes the module defines."""
    names = sorted(
        name
        for name, value in vars(emission).items()
        if not name.startswith("_")
        and callable(value)
        and getattr(value, "__module__", None) == emission.__name__
    )
    return {"public_names": np.array(names)}


def emission_results(emission):
    """Every result of the module on the fixed inputs (float32 under the default precision, float64 under
    ``jax.enable_x64``)."""
    results = {}
    results.update(public_names(emission))
    results.update(constants(emission))
    results.update(host_results(emission))
    results.update(kernel_results(emission, jnp.float32))
    results.update(map_results(emission, jnp.float32))
    with jax.enable_x64(True):
        results.update(kernel_results(emission, jnp.float64))
        results.update(map_results(emission, jnp.float64))
    return results


def _library_commit():
    """The commit of the checkout the imported ``astronomix`` comes from, and its uncommitted library changes."""
    import astronomix

    package = os.path.dirname(os.path.abspath(astronomix.__file__))
    commit = subprocess.run(
        ["git", "-C", package, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", package, "status", "--porcelain", "--", "."], capture_output=True, text=True, check=True
    ).stdout.strip()
    return package, commit, dirty


def main(output_path):
    from astronomix.analysis_helpers import emission

    package, commit, dirty = _library_commit()
    if dirty:
        raise SystemExit(f"the library at {package} has uncommitted changes:\n{dirty}")
    results = {
        "meta/library_path": np.array(package),
        "meta/commit": np.array(commit),
        "meta/jax_version": np.array(jax.__version__),
    }
    results.update(emission_results(emission))
    np.savez_compressed(output_path, **results)
    print(f"{len(results)} arrays from {package} at {commit} -> {output_path}")


if __name__ == "__main__":
    main(sys.argv[1])
