"""
The options of the port (``port/PORT_SPEC.md``, decision D12) and the rules ``finalize_config`` applies to them.

    JAX_PLATFORMS=cpu python -m pytest pytests/port/test_port_options.py
"""

# testing
import pytest

# astronomix constants
from astronomix import FINITE_VOLUME
from astronomix.option_classes.simulation_config import ISOTHERMAL

# astronomix containers
from astronomix import (
    SimulationConfig,
    SimulationParams,
)
from astronomix._modules._cgols_wind.cgols_wind_options import CGOLSWindConfig, CGOLSWindParams
from astronomix._modules._chemistry.chemistry_options import ChemistryConfig, ChemistryParams
from astronomix._modules._cooling.cooling_options import CoolingConfig, CoolingParams

# astronomix functions
from astronomix import (
    finalize_config,
    get_registered_variables,
)


def test_defaults():
    """The new options are off by default, and the containers are the ones of the option modules."""
    config = SimulationConfig()
    assert config.cgols_wind_config == CGOLSWindConfig() and not config.cgols_wind_config.cgols_wind
    assert config.chemistry_config == ChemistryConfig() and not config.chemistry_config.chemistry
    assert config.monitor_diagnostics is False
    assert config.monitor_diagnostics_interval == 1
    params = SimulationParams()
    assert isinstance(params.cgols_wind_params, CGOLSWindParams)
    assert isinstance(params.chemistry_params, ChemistryParams)
    assert params.step_start_time == 0.0
    # the fork's cooling options are a superset of upstream's, with upstream's defaults
    assert isinstance(config.cooling_config, CoolingConfig)
    assert isinstance(params.cooling_params, CoolingParams)
    assert config.cooling_config.cooling is False


def _finalize(config):
    """Finalize ``config`` for a 1D state of 16 cells."""
    return finalize_config(config, (get_registered_variables(config).num_vars, 16))


def test_chemistry_with_finite_volume_not_ported():
    """The finite-volume chemistry of the fork is not ported: finalize_config says so and points to the spec."""
    config = SimulationConfig(
        num_cells=16,
        solver_mode=FINITE_VOLUME,
        chemistry_config=ChemistryConfig(chemistry=True),
    )
    with pytest.raises(NotImplementedError, match=r"PORT_SPEC\.md, section 3"):
        _finalize(config)


@pytest.mark.parametrize(
    "option",
    [
        {"cgols_wind_config": CGOLSWindConfig(cgols_wind=True)},
        {"chemistry_config": ChemistryConfig(chemistry=True)},
    ],
)
def test_barotropic_gas_rejects_the_energy_sources(option):
    """A barotropic gas rejects the CGOLS wind and the chemistry, as it rejects the cooling and the stellar wind."""
    config = SimulationConfig(num_cells=16, equation_of_state=ISOTHERMAL, **option)
    with pytest.raises(ValueError, match="barotropic gas"):
        _finalize(config)
