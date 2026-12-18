import pytest

from battery_dispatch.params import BatteryParams, EconomicParams


@pytest.fixture
def params() -> BatteryParams:
    """The exercise battery: 2 MW / 4 MWh, 5% loss on the way in and out."""
    return BatteryParams(
        max_charge_mw=2.0,
        max_discharge_mw=2.0,
        capacity_mwh=4.0,
        charge_loss=0.05,
        discharge_loss=0.05,
    )


@pytest.fixture
def economics() -> EconomicParams:
    """The exercise economics: 10 years or 5,000 cycles, 0.001% per cycle, £500k, £5k a year."""
    return EconomicParams(
        lifetime_years=10.0,
        lifetime_cycles=5000.0,
        degradation_pct_per_cycle=0.001,
        capex_gbp=500_000.0,
        fixed_cost_gbp_per_year=5_000.0,
    )
