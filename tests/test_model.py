import pytest

from battery_dispatch.model import solve_market_1

ROUND_TRIP = 0.95 * 0.95  # 0.9025: energy kept after charging and discharging


def test_buys_cheap_then_sells_dear(params):
    result = solve_market_1([10.0, 100.0], soc_start_mwh=0.0, params=params)
    # Charge 2 MW for half an hour (1 MWh in, 0.95 stored), sell it all in the next half-hour.
    assert result.profit_gbp == pytest.approx(100 * ROUND_TRIP - 10 * 1.0)
    assert result.charge_mw[0] == pytest.approx(2.0)
    assert result.discharge_mw[1] == pytest.approx(0.95 * 0.95 / 0.5)


def test_flat_prices_mean_no_trading(params):
    # Round trip loses ~10% of the energy, so buying and selling at the same price loses money.
    result = solve_market_1([50.0] * 4, soc_start_mwh=0.0, params=params)
    assert result.profit_gbp == pytest.approx(0.0)
    assert result.charge_mw.sum() == pytest.approx(0.0)


def test_never_stores_more_than_capacity(params):
    prices = [5.0] * 12 + [200.0] * 12
    result = solve_market_1(prices, soc_start_mwh=0.0, params=params)
    assert result.soc_mwh.max() == pytest.approx(params.capacity_mwh)  # fills up...
    assert result.soc_mwh.max() <= params.capacity_mwh + 1e-9  # ...but never beyond


def test_uses_energy_already_in_the_battery(params):
    result = solve_market_1([100.0, 100.0], soc_start_mwh=2.0, params=params)
    # Nothing to buy; sell what is stored: 2 MWh * 0.95 reaches the grid at £100.
    assert result.profit_gbp == pytest.approx(2.0 * 0.95 * 100)
    assert result.soc_mwh[-1] == pytest.approx(0.0)
