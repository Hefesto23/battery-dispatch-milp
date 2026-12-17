import pytest

from battery_dispatch.params import BatteryParams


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
