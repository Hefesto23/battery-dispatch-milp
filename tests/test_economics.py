import math
from types import SimpleNamespace

import numpy as np
import pytest

from battery_dispatch.economics import summarise
from battery_dispatch.params import EconomicParams
from battery_dispatch.rolling import run_rolling

DAY_2019 = 48 * 365
DAY_2020 = 48 * 366  # 2020 is a leap year

# The exercise numbers: 10 years, 5000 cycles, 0.001% per cycle, £500k capex, £5k per year.
ECON = EconomicParams(10.0, 5000.0, 0.001, 500_000.0, 5_000.0)


def blank_plan(n):
    zeros = np.zeros(n)
    return SimpleNamespace(
        charge_m1_mw=zeros.copy(),
        discharge_m1_mw=zeros.copy(),
        charge_m2_mw=zeros.copy(),
        discharge_m2_mw=zeros.copy(),
    )


def buy_cheap_sell_dear(plan, prices, step, market):
    """Charge 2 MW for the half-hour at ``step`` and sell 1.805 MW in the next one.

    Prices are [10, 100]: the profit is 100 * 1.805 * 0.5 - 10 * 2 * 0.5 = 80.25, and the
    0.95 MWh taken out of the storage is 0.95 / 4 = 0.2375 of a cycle.
    """
    getattr(plan, f"charge_{market}_mw")[step] = 2.0
    getattr(plan, f"discharge_{market}_mw")[step + 1] = 1.805
    prices[step : step + 2] = [10.0, 100.0]


def test_revenue_and_cycles_are_split_by_market_and_year(params):
    n = DAY_2019 + DAY_2020
    years = np.concatenate([np.full(DAY_2019, 2019), np.full(DAY_2020, 2020)])
    plan = blank_plan(n)
    m1 = np.zeros(n)
    buy_cheap_sell_dear(plan, m1, 0, "m1")  # Market 1, first half-hours of 2019

    # Market 2, first two hours of 2020: charge for one hour, then sell 1.805 MW for one hour.
    m2 = np.zeros(n // 2)
    hour = DAY_2019 // 2
    plan.charge_m2_mw[DAY_2019 : DAY_2019 + 2] = 2.0
    plan.discharge_m2_mw[DAY_2019 + 2 : DAY_2019 + 4] = 1.805
    m2[hour : hour + 2] = [10.0, 100.0]

    summary = summarise(plan, m1, m2, years, params, ECON)

    y2019, y2020 = summary.years
    assert (y2019.year, y2020.year) == (2019, 2020)
    assert y2019.coverage == pytest.approx(1.0)
    assert y2020.coverage == pytest.approx(1.0)  # the leap year is also a full year
    assert y2019.revenue_m1_gbp == pytest.approx(80.25)
    assert y2019.revenue_m2_gbp == pytest.approx(0.0)
    assert y2019.cycles == pytest.approx(0.2375)
    assert y2020.revenue_m1_gbp == pytest.approx(0.0)
    assert y2020.revenue_m2_gbp == pytest.approx(0.5 * (100 * 1.805 * 2 - 10 * 2.0 * 2))
    assert y2020.cycles == pytest.approx(1.9 / 4)  # 1.805 MW for an hour takes 1.9 MWh out
    assert y2019.fixed_cost_gbp == pytest.approx(5000.0)
    assert y2019.net_profit_gbp == pytest.approx(80.25 - 5000.0)
    assert summary.capacity_retained == pytest.approx(1 - 1e-5 * (0.2375 + 0.475))


def test_a_busy_battery_is_limited_by_calendar_life_then_by_cycles(params):
    # The same trade every day of 2019: 365 * 80.25 of revenue and 365 * 0.2375 cycles.
    plan, m1 = blank_plan(DAY_2019), np.zeros(DAY_2019)
    for day in range(365):
        buy_cheap_sell_dear(plan, m1, 48 * day, "m1")
    years = np.full(DAY_2019, 2019)

    summary = summarise(plan, m1, None, years, params, ECON)
    revenue, cycles = 365 * 80.25, 365 * 0.2375
    assert summary.revenue_per_year_gbp == pytest.approx(revenue)
    assert summary.net_profit_per_year_gbp == pytest.approx(revenue - 5000.0)
    assert summary.cycles_per_year == pytest.approx(cycles)
    # 5000 cycles would last 57 years, so the 10-year calendar life is the limit.
    assert summary.years_to_cycle_limit == pytest.approx(5000.0 / cycles)
    assert summary.lifetime_years == pytest.approx(10.0)
    assert summary.payback_years == pytest.approx(500_000.0 / (revenue - 5000.0))
    assert summary.lifetime_net_value_gbp == pytest.approx(10.0 * (revenue - 5000.0) - 500_000.0)

    # A battery rated for only 100 cycles is worn out first.
    short_lived = EconomicParams(10.0, 100.0, 0.001, 500_000.0, 5_000.0)
    worn = summarise(plan, m1, None, years, params, short_lived)
    assert worn.lifetime_years == pytest.approx(100.0 / cycles)
    assert worn.lifetime_years < 10.0


def test_a_partial_year_is_prorated_and_annualised(params):
    # Ten days of 2018: one trade, 80.25 of revenue.
    n = 48 * 10
    plan, m1 = blank_plan(n), np.zeros(n)
    buy_cheap_sell_dear(plan, m1, 0, "m1")
    summary = summarise(plan, m1, None, np.full(n, 2018), params, ECON)

    (year,) = summary.years
    assert year.coverage == pytest.approx(10 / 365)
    assert year.fixed_cost_gbp == pytest.approx(5000.0 * 10 / 365)  # not a full year of cost
    assert summary.revenue_per_year_gbp == pytest.approx(80.25 * 365 / 10)
    assert summary.net_profit_per_year_gbp == pytest.approx(80.25 * 365 / 10 - 5000.0)


def test_no_trading_means_no_cycles_and_no_payback(params):
    n = DAY_2019
    summary = summarise(blank_plan(n), np.zeros(n), None, np.full(n, 2019), params, ECON)
    assert summary.cycles_per_year == 0.0
    assert math.isinf(summary.years_to_cycle_limit)
    assert summary.lifetime_years == pytest.approx(10.0)  # only the calendar limits it
    assert math.isinf(summary.payback_years)
    assert summary.net_profit_per_year_gbp == pytest.approx(-5000.0)
    assert summary.lifetime_net_value_gbp == pytest.approx(-10 * 5000.0 - 500_000.0)
    assert summary.capacity_retained == pytest.approx(1.0)


def test_cycles_match_the_energy_balance_of_a_real_dispatch(params):
    # Whatever goes into the storage either comes out again or is still there at the end,
    # so cycles * capacity = energy stored in + starting energy - final energy.
    rng = np.random.default_rng(5)
    m1, m2 = rng.normal(60, 40, 144), rng.normal(60, 40, 72)
    plan = run_rolling(m1, m2, params, soc_start_mwh=1.0)
    summary = summarise(plan, m1, m2, np.full(144, 2018), params, ECON)

    stored_in = 0.95 * 0.5 * plan.charge_mw.sum()
    taken_out = summary.years[0].cycles * params.capacity_mwh
    assert taken_out == pytest.approx(stored_in + 1.0 - plan.soc_mwh[-1], abs=1e-6)
    assert summary.years[0].revenue_gbp == pytest.approx(plan.profit_gbp)


def test_rejects_inputs_that_do_not_fit_the_plan(params):
    plan, years = blank_plan(4), np.full(4, 2019)
    with pytest.raises(ValueError, match="years has 3"):
        summarise(plan, np.zeros(4), None, years[:3], params, ECON)
    with pytest.raises(ValueError, match="Market 1 has 3"):
        summarise(plan, np.zeros(3), None, years, params, ECON)
    with pytest.raises(ValueError, match="Market 2 has 3"):
        summarise(plan, None, np.zeros(3), years, params, ECON)
    with pytest.raises(ValueError, match="empty"):
        summarise(blank_plan(0), None, None, [], params, ECON)
