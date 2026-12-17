from types import SimpleNamespace

import numpy as np
import pytest

from battery_dispatch.model import solve_dispatch
from battery_dispatch.rolling import run_rolling
from battery_dispatch.validate import InvalidDispatchError, validate_dispatch

PRICES_M1 = [10.0, 100.0]


def make_plan(**overrides):
    """A correct hand-made plan for prices [10, 100]: charge 2 MW, then sell 1.805 MW.

    Charging 2 MW for half an hour stores 0.95 MWh; selling 1.805 MW for half an hour takes
    0.95 MWh out of storage. Profit: 100 * 1.805 * 0.5 - 10 * 2 * 0.5 = 80.25.
    """
    fields = {
        "charge_m1_mw": np.array([2.0, 0.0]),
        "discharge_m1_mw": np.array([0.0, 1.805]),
        "charge_m2_mw": np.zeros(2),
        "discharge_m2_mw": np.zeros(2),
        "soc_mwh": np.array([0.95, 0.0]),
        "profit_gbp": 80.25,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_a_correct_plan_passes(params):
    report = validate_dispatch(make_plan(), PRICES_M1, None, params)
    assert report.ok
    assert report.violations == ()
    assert report.profit_gbp == pytest.approx(80.25)
    assert report.max_balance_error_mwh == pytest.approx(0.0, abs=1e-9)
    report.raise_if_invalid()  # does not raise


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        pytest.param(
            {"charge_m1_mw": np.array([2.5, 0.0]), "soc_mwh": np.array([1.1875, 0.2375])},
            "charge exceeds",
            id="charge-above-the-limit",
        ),
        pytest.param(
            {"charge_m1_mw": np.array([2.0, 1.0]), "discharge_m1_mw": np.array([0.5, 1.805])},
            "simultaneously",
            id="charge-and-discharge-together",
        ),
        pytest.param({"soc_mwh": np.array([4.5, 0.0])}, "capacity", id="above-capacity"),
        pytest.param(
            {"soc_mwh": np.array([0.5, 0.0])}, "does not follow", id="energy-from-nowhere"
        ),
        pytest.param({"discharge_m1_mw": np.array([-0.1, 1.805])}, "negative", id="negative-flow"),
        pytest.param({"profit_gbp": 999.0}, "reported profit", id="wrong-profit"),
        pytest.param(
            {"charge_m2_mw": np.array([1.0, 1.0])},
            "no prices",
            id="flows-in-a-market-with-no-prices",
        ),
    ],
)
def test_each_broken_rule_is_reported(params, overrides, expected):
    report = validate_dispatch(make_plan(**overrides), PRICES_M1, None, params)
    assert not report.ok
    assert any(expected in problem for problem in report.violations)
    with pytest.raises(InvalidDispatchError, match=expected):
        report.raise_if_invalid()


def test_market_2_must_hold_one_power_for_the_whole_hour(params):
    plan = make_plan(
        charge_m1_mw=np.zeros(2),
        discharge_m1_mw=np.zeros(2),
        charge_m2_mw=np.array([1.0, 0.5]),  # two different powers inside one hour
        soc_mwh=np.array([0.475, 0.7125]),
        profit_gbp=-0.5 * 50 * 1.5,
    )
    report = validate_dispatch(plan, None, [50.0], params)
    assert any("two half-hours of an hour" in problem for problem in report.violations)


def test_a_malformed_plan_is_reported_not_crashed(params):
    plan = make_plan(soc_mwh=np.array([0.95]))  # one entry short
    report = validate_dispatch(plan, PRICES_M1, None, params)
    assert report.violations == ("the plan's arrays have different lengths",)
    plan = make_plan(soc_mwh=np.array([np.nan, 0.0]))
    assert not validate_dispatch(plan, PRICES_M1, None, params).ok


def test_prices_that_do_not_fit_the_plan_are_a_caller_error(params):
    with pytest.raises(ValueError, match="Market 1 has 3 prices"):
        validate_dispatch(make_plan(), [1.0, 2.0, 3.0], None, params)
    with pytest.raises(ValueError, match="Market 2 has 2 prices"):
        validate_dispatch(make_plan(), PRICES_M1, [1.0, 2.0], params)


# --- Against the real optimiser ------------------------------------------------------------


def test_the_validator_agrees_with_the_rolling_dispatch(params):
    rng = np.random.default_rng(3)
    m1, m2 = rng.normal(60, 40, 144), rng.normal(60, 40, 72)  # three days, some negative prices
    result = run_rolling(m1, m2, params, soc_start_mwh=1.0)
    report = validate_dispatch(result, m1, m2, params, soc_start_mwh=1.0)
    assert report.ok, report.violations
    assert report.profit_gbp == pytest.approx(result.profit_gbp)


def test_the_validator_agrees_with_single_market_runs(params):
    rng = np.random.default_rng(4)
    m1, m2 = rng.normal(60, 40, 96), rng.normal(60, 40, 48)
    only_m1 = run_rolling(m1, None, params)
    assert validate_dispatch(only_m1, m1, None, params).ok
    only_m2 = run_rolling(None, m2, params)
    assert validate_dispatch(only_m2, None, m2, params).ok


def test_the_validator_catches_the_plan_the_binary_exists_to_prevent(params):
    # Without the binary the optimiser buys in Market 1 and sells in Market 2 in the same
    # half-hour. The validator knows nothing about the model, and still rejects the plan.
    m1, m2 = [10.0, 10.0], [100.0]
    cheating = solve_dispatch(m1, m2, 0.0, params, forbid_simultaneous=False)
    report = validate_dispatch(cheating, m1, m2, params)
    assert any("simultaneously" in problem for problem in report.violations)
    honest = solve_dispatch(m1, m2, 0.0, params)
    assert validate_dispatch(honest, m1, m2, params).ok
