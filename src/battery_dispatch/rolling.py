"""Rolling-horizon dispatch: plan one day at a time, looking one day further ahead.

Solving the whole three years in one go would assume the operator knows every future price.
Instead, at the start of each day the optimiser sees that day plus ``lookahead_steps`` more
(24 h by default) with perfect foresight *inside that window only*, and the plan is kept
for the first day alone. The next day is planned from the energy actually left in the
battery, so the state of charge is chained from one window to the next.

Windows are cut by row position, not by timestamp: ``data.py`` rebuilds a clean 30-minute
grid, so every day has exactly 48 half-hours even on clock-change days.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np

from battery_dispatch.model import HALF_HOUR, Dispatch, solve_dispatch
from battery_dispatch.params import BatteryParams

logger = logging.getLogger(__name__)

STEPS_PER_DAY = 48  # half-hours


def run_rolling(
    prices_m1: Sequence[float] | None,
    prices_m2: Sequence[float] | None,
    params: BatteryParams,
    *,
    soc_start_mwh: float = 0.0,
    decision_steps: int = STEPS_PER_DAY,
    lookahead_steps: int = STEPS_PER_DAY,
    wear_cost_gbp_per_mwh: float = 0.0,
) -> Dispatch:
    """Dispatch the battery over the whole price history, one window at a time.

    Args:
        prices_m1: Market 1 prices in GBP/MWh, one per half-hour, or ``None`` to skip it.
        prices_m2: Market 2 prices in GBP/MWh, one per *hour*, or ``None`` to skip it.
        params: Battery specification.
        soc_start_mwh: Energy stored before the first half-hour.
        decision_steps: Half-hours decided (and kept) per window. Must be even so that every
            window starts on the hour, which Market 2 needs.
        lookahead_steps: Extra half-hours the optimiser can see beyond the decided ones.
            Zero means each day is planned blind to the next.
        wear_cost_gbp_per_mwh: Cost per MWh taken out of the storage, passed to every window
            (see ``solve_dispatch``). Zero ignores wear.

    Returns:
        One ``Dispatch`` for the full history. Its ``profit_gbp`` is the profit actually
        earned by the kept decisions, not the (higher) profit the windows promised.
    """
    p1, p2, n = _check_inputs(prices_m1, prices_m2, decision_steps, lookahead_steps)
    windows = list(range(0, n, decision_steps))
    logger.info("Rolling dispatch over %d half-hours in %d windows", n, len(windows))

    kept: list[tuple[Dispatch, int]] = []
    soc_mwh = soc_start_mwh
    for number, start in enumerate(windows, start=1):
        steps = min(decision_steps, n - start)  # the last window may be shorter
        end = min(start + decision_steps + lookahead_steps, n)
        window = solve_dispatch(
            None if p1 is None else p1[start:end],
            None if p2 is None else p2[start // 2 : end // 2],
            soc_mwh,
            params,
            wear_cost_gbp_per_mwh=wear_cost_gbp_per_mwh,
        )
        kept.append((window, steps))
        soc_mwh = float(window.soc_mwh[steps - 1])  # energy left when the next window starts
        logger.debug("Window %d/%d: start soc %.3f MWh", number, len(windows), soc_mwh)
    return _stitch(kept, p1, p2)


def _stitch(
    kept: list[tuple[Dispatch, int]], p1: np.ndarray | None, p2: np.ndarray | None
) -> Dispatch:
    """Join the kept part of every window and recompute the profit those decisions earned."""

    def joined(field: str) -> np.ndarray:
        return np.concatenate([getattr(window, field)[:steps] for window, steps in kept])

    charge_m1, discharge_m1 = joined("charge_m1_mw"), joined("discharge_m1_mw")
    charge_m2, discharge_m2 = joined("charge_m2_mw"), joined("discharge_m2_mw")

    profit = 0.0
    if p1 is not None:
        profit += HALF_HOUR * float(np.sum(p1 * (discharge_m1 - charge_m1)))
    if p2 is not None:  # an hourly price applies to both of its half-hours
        profit += HALF_HOUR * float(np.sum(np.repeat(p2, 2) * (discharge_m2 - charge_m2)))
    return Dispatch(
        charge_mw=charge_m1 + charge_m2,
        discharge_mw=discharge_m1 + discharge_m2,
        soc_mwh=joined("soc_mwh"),
        profit_gbp=profit,
        charge_m1_mw=charge_m1,
        discharge_m1_mw=discharge_m1,
        charge_m2_mw=charge_m2,
        discharge_m2_mw=discharge_m2,
    )


def _check_inputs(
    prices_m1: Sequence[float] | None,
    prices_m2: Sequence[float] | None,
    decision_steps: int,
    lookahead_steps: int,
) -> tuple[np.ndarray | None, np.ndarray | None, int]:
    """Validate everything up front, so a bad price in year 3 does not fail after minutes."""
    if prices_m1 is None and prices_m2 is None:
        raise ValueError("Give prices for at least one market")
    p1 = None if prices_m1 is None else np.asarray(prices_m1, dtype=float)
    p2 = None if prices_m2 is None else np.asarray(prices_m2, dtype=float)
    if p1 is not None and p2 is not None and len(p1) != 2 * len(p2):
        raise ValueError(
            f"Market 1 has {len(p1)} prices but Market 2 has {len(p2)}; "
            "expected exactly two half-hours per hour."
        )
    n = len(p1) if p1 is not None else 2 * len(p2)
    if n == 0:
        raise ValueError("There are no prices to dispatch against")
    for prices in (p1, p2):
        if prices is not None and not np.isfinite(prices).all():
            raise ValueError("Prices must be finite numbers")
    if decision_steps < 2 or decision_steps % 2:
        raise ValueError("decision_steps must be a positive even number of half-hours")
    if lookahead_steps < 0 or lookahead_steps % 2:
        raise ValueError("lookahead_steps must be an even number of half-hours")
    return p1, p2, n
