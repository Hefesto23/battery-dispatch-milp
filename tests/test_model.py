import numpy as np
import pytest

from battery_dispatch.model import solve_dispatch, solve_market_1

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


# --- Two markets -------------------------------------------------------------------------


def test_market_2_commits_the_same_power_for_the_whole_hour(params):
    # Market 2 only, hours priced [10, 100]: charge all of hour 0, sell all of hour 1.
    result = solve_dispatch(None, [10.0, 100.0], soc_start_mwh=0.0, params=params)
    # 2 MW for an hour: 2 MWh in, 1.9 stored, 1.9 * 0.95 = 1.805 MWh delivered in one hour.
    assert result.profit_gbp == pytest.approx(100 * 2 * ROUND_TRIP - 10 * 2.0)
    assert result.charge_m2_mw == pytest.approx([2.0, 2.0, 0.0, 0.0])
    assert result.discharge_m2_mw == pytest.approx([0.0, 0.0, 1.805, 1.805])
    assert result.charge_m1_mw.sum() == 0.0
    assert result.discharge_m1_mw.sum() == 0.0


def test_an_hourly_price_leaves_nothing_to_trade_inside_the_hour(params):
    # One price for the whole hour: no spread to exploit, so the hourly market does nothing...
    hourly = solve_dispatch(None, [50.0], soc_start_mwh=0.0, params=params)
    assert hourly.profit_gbp == pytest.approx(0.0)
    # ...while half-hourly prices with the same average do offer a spread.
    half_hourly = solve_dispatch([10.0, 90.0], None, soc_start_mwh=0.0, params=params)
    assert half_hourly.profit_gbp > 0.0


def test_an_identical_second_market_adds_nothing(params):
    # Same prices in both markets and the same 2 MW connection: the optimum cannot grow.
    # If each market had its own 2 MW, the profit would double.
    hourly = [10.0, 100.0]
    only_m2 = solve_dispatch(None, hourly, soc_start_mwh=0.0, params=params)
    both = solve_dispatch(np.repeat(hourly, 2), hourly, soc_start_mwh=0.0, params=params)
    assert both.profit_gbp == pytest.approx(only_m2.profit_gbp)
    assert both.charge_mw.max() <= params.max_charge_mw + 1e-9


@pytest.mark.parametrize(
    ("price_m2", "expected_profit", "market_used"),
    [
        (105.0, 0.95 * 105, "m2"),  # Market 2 pays more: sell the 0.95 MWh there
        (95.0, 0.95 * 100, "m1"),  # Market 1 pays more
    ],
)
def test_sells_in_the_market_that_pays_more(params, price_m2, expected_profit, market_used):
    # Prices stay within 10% of each other on purpose: further apart, the plan could buy in
    # one market and sell in the other in the same half-hour (blocked in the next step).
    result = solve_dispatch([100.0, 100.0], [price_m2], soc_start_mwh=1.0, params=params)
    assert result.profit_gbp == pytest.approx(expected_profit)
    used, unused = (
        (result.discharge_m2_mw, result.discharge_m1_mw)
        if market_used == "m2"
        else (result.discharge_m1_mw, result.discharge_m2_mw)
    )
    assert used.sum() > 0.0
    assert unused.sum() == pytest.approx(0.0)


def test_the_connection_limit_is_shared_between_markets(params):
    # Full battery, the same price everywhere: at most 2 MW leaves in total, not 2 per market.
    result = solve_dispatch([100.0, 100.0], [100.0], soc_start_mwh=4.0, params=params)
    assert result.discharge_mw.max() <= params.max_discharge_mw + 1e-9
    assert result.profit_gbp == pytest.approx(2.0 * 100.0)  # 2 MW for one hour
    split = result.discharge_m1_mw + result.discharge_m2_mw
    assert split == pytest.approx(result.discharge_mw)


def test_rejects_inconsistent_inputs(params):
    with pytest.raises(ValueError, match="at least one market"):
        solve_dispatch(None, None, soc_start_mwh=0.0, params=params)
    with pytest.raises(ValueError, match="two half-hours per hour"):
        solve_dispatch([1.0, 2.0, 3.0], [1.0], soc_start_mwh=0.0, params=params)
    with pytest.raises(ValueError, match="finite"):
        solve_dispatch([1.0, float("nan")], None, soc_start_mwh=0.0, params=params)
    with pytest.raises(ValueError, match="soc_start_mwh"):
        solve_dispatch([1.0, 2.0], None, soc_start_mwh=5.0, params=params)
