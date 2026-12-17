import numpy as np
import pytest

from battery_dispatch.model import solve_dispatch
from battery_dispatch.rolling import run_rolling

ROUND_TRIP = 0.95 * 0.95


def _soc_from_flows(result, soc_start_mwh):
    """Rebuild the state of charge from the charge and discharge alone."""
    energy = soc_start_mwh + np.cumsum(
        0.95 * 0.5 * result.charge_mw - 0.5 / 0.95 * result.discharge_mw
    )
    return energy


def test_one_window_equals_a_direct_solve(params):
    rng = np.random.default_rng(0)
    m1, m2 = rng.normal(60, 30, 48), rng.normal(60, 30, 24)
    rolled = run_rolling(m1, m2, params)
    direct = solve_dispatch(m1, m2, 0.0, params)
    assert rolled.profit_gbp == pytest.approx(direct.profit_gbp)
    assert rolled.soc_mwh == pytest.approx(direct.soc_mwh)


@pytest.mark.parametrize("steps", [192, 120, 50])
def test_energy_is_conserved_across_window_boundaries(params, steps):
    # 192 = four whole days, 120 and 50 end in a shorter final window.
    rng = np.random.default_rng(1)
    m1, m2 = rng.normal(60, 40, steps), rng.normal(60, 40, steps // 2)
    result = run_rolling(m1, m2, params, soc_start_mwh=1.0)
    assert len(result.charge_mw) == steps
    # If the SoC were not chained, it would jump at midnight and this would not match.
    assert result.soc_mwh == pytest.approx(_soc_from_flows(result, 1.0), abs=1e-6)
    assert result.soc_mwh.max() <= params.capacity_mwh + 1e-9
    assert result.soc_mwh.min() >= -1e-9


def test_lookahead_lets_the_battery_prepare_for_tomorrow(params):
    # Two days at £190: too dear to buy for resale at £200, since 200 * 0.9025 < 190.
    # The last hour of day 1 is cheap (£10), the first hour of day 2 dear (£200).
    prices = np.full(96, 190.0)
    prices[46:48] = 10.0
    prices[48:50] = 200.0

    with_lookahead = run_rolling(prices, None, params)
    # Charge 2 MW over the cheap hour (1.9 MWh stored) and sell it at £200 the next morning.
    assert with_lookahead.soc_mwh[47] == pytest.approx(1.9)
    assert with_lookahead.profit_gbp == pytest.approx(200 * 2 * ROUND_TRIP - 10 * 2.0)

    blind = run_rolling(prices, None, params, lookahead_steps=0)
    # Planning each day blind, there is no reason to hold energy overnight.
    assert blind.soc_mwh[47] == pytest.approx(0.0)
    assert blind.profit_gbp == pytest.approx(0.0)


def test_profit_is_what_the_kept_decisions_earn(params):
    rng = np.random.default_rng(2)
    m1, m2 = rng.normal(60, 40, 144), rng.normal(60, 40, 72)
    result = run_rolling(m1, m2, params)
    earned = 0.5 * np.sum(m1 * (result.discharge_m1_mw - result.charge_m1_mw))
    earned += 0.5 * np.sum(np.repeat(m2, 2) * (result.discharge_m2_mw - result.charge_m2_mw))
    assert result.profit_gbp == pytest.approx(earned)


def test_rejects_bad_arguments(params):
    prices = np.ones(96)
    with pytest.raises(ValueError, match="at least one market"):
        run_rolling(None, None, params)
    with pytest.raises(ValueError, match="two half-hours per hour"):
        run_rolling(prices, np.ones(10), params)
    with pytest.raises(ValueError, match="finite"):
        run_rolling(np.append(prices, np.nan), None, params)
    with pytest.raises(ValueError, match="no prices"):
        run_rolling([], None, params)
    with pytest.raises(ValueError, match="decision_steps"):
        run_rolling(prices, None, params, decision_steps=47)
    with pytest.raises(ValueError, match="lookahead_steps"):
        run_rolling(prices, None, params, lookahead_steps=-2)
