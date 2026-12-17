"""Independent check that a dispatch plan respects every rule of the exercise.

This module deliberately imports nothing from ``model.py`` or ``rolling.py``. It receives the
finished plan, the prices and the battery specification, and recomputes everything from
scratch with plain array arithmetic. If the optimisation model had a mistake in its
formulation, a validator built from the same code would repeat it; this one would disagree.

Rules checked, for every half-hour ``t`` (charge and discharge are the totals over both
markets):

* power: ``charge <= max_charge`` and ``discharge <= max_discharge``, never negative;
* no simultaneous charge and discharge;
* energy: the stored energy follows ``s[t] = s[t-1] + (1-loss_in)*dt*charge -
  dt/(1-loss_out)*discharge`` and stays between 0 and the capacity. Because the balance
  uses the totals of both markets, the same energy can never be sold twice;
* Market 2 commits one constant power for both half-hours of each hour;
* a market without prices has no flows;
* the reported profit equals the profit recomputed from prices and flows.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from battery_dispatch.params import BatteryParams

_DT = 0.5  # hours per step; repeated here on purpose, see the module docstring


class DispatchLike(Protocol):
    """Anything with these arrays (one entry per half-hour) and a profit."""

    charge_m1_mw: np.ndarray
    discharge_m1_mw: np.ndarray
    charge_m2_mw: np.ndarray
    discharge_m2_mw: np.ndarray
    soc_mwh: np.ndarray
    profit_gbp: float


class InvalidDispatchError(ValueError):
    """Raised when a dispatch plan breaks one or more rules."""


@dataclass(frozen=True)
class ValidationReport:
    """Result of checking a plan: the broken rules, plus the numbers behind the check."""

    violations: tuple[str, ...]
    max_balance_error_mwh: float  # largest gap between reported and recomputed stored energy
    max_overlap_mw: float  # largest power charging and discharging in the same half-hour
    profit_gbp: float  # recomputed from the prices and the flows

    @property
    def ok(self) -> bool:
        return not self.violations

    def raise_if_invalid(self) -> None:
        if self.violations:
            listing = "\n".join(f"  - {problem}" for problem in self.violations)
            raise InvalidDispatchError(
                f"Dispatch plan breaks {len(self.violations)} rule(s):\n{listing}"
            )


def validate_dispatch(
    plan: DispatchLike,
    prices_m1: Sequence[float] | None,
    prices_m2: Sequence[float] | None,
    params: BatteryParams,
    *,
    soc_start_mwh: float = 0.0,
    tolerance: float = 1e-6,
) -> ValidationReport:
    """Check ``plan`` against the rules in the module docstring.

    Args:
        plan: The dispatch to check; arrays have one entry per half-hour.
        prices_m1: Market 1 prices (one per half-hour) or ``None`` if it was not traded.
        prices_m2: Market 2 prices (one per *hour*) or ``None`` if it was not traded.
        params: Battery specification.
        soc_start_mwh: Energy stored before the first half-hour.
        tolerance: Allowed numerical slack, in MW or MWh.

    Raises:
        ValueError: If the prices do not match the length of the plan (a caller mistake,
            not a broken rule).
    """
    c1 = np.asarray(plan.charge_m1_mw, dtype=float)
    d1 = np.asarray(plan.discharge_m1_mw, dtype=float)
    c2 = np.asarray(plan.charge_m2_mw, dtype=float)
    d2 = np.asarray(plan.discharge_m2_mw, dtype=float)
    soc = np.asarray(plan.soc_mwh, dtype=float)
    p1 = None if prices_m1 is None else np.asarray(prices_m1, dtype=float)
    p2 = None if prices_m2 is None else np.asarray(prices_m2, dtype=float)

    n = len(c1)
    if n == 0:
        raise ValueError("The plan is empty")
    if p1 is not None and len(p1) != n:
        raise ValueError(f"Market 1 has {len(p1)} prices for a plan of {n} half-hours")
    if p2 is not None and 2 * len(p2) != n:
        raise ValueError(f"Market 2 has {len(p2)} prices for a plan of {n} half-hours")
    if not 0 <= soc_start_mwh <= params.capacity_mwh + tolerance:
        raise ValueError(f"soc_start_mwh must be in [0, {params.capacity_mwh}]")

    arrays = {"charge_m1": c1, "discharge_m1": d1, "charge_m2": c2, "discharge_m2": d2, "soc": soc}
    if any(len(values) != n for values in arrays.values()):
        return _broken("the plan's arrays have different lengths")
    if not all(np.isfinite(values).all() for values in arrays.values()):
        return _broken("the plan contains NaN or infinite values")

    problems: list[str] = []

    for name, values in arrays.items():
        if values.min() < -tolerance:
            problems.append(f"{name} is negative ({_worst(-values)})")

    # Market 2 is one constant commitment per hour; a market without prices has no flows.
    paired = n - n % 2
    for name, values in (("charge_m2", c2), ("discharge_m2", d2)):
        gap = np.abs(values[0:paired:2] - values[1:paired:2])
        if gap.size and gap.max() > tolerance:
            problems.append(f"{name} differs between the two half-hours of an hour ({_worst(gap)})")
        if n % 2 and values[-1] > tolerance:
            problems.append(f"{name} has power in an incomplete final hour")
    for market, prices, flows in (("Market 1", p1, (c1, d1)), ("Market 2", p2, (c2, d2))):
        if prices is None and max(values.max() for values in flows) > tolerance:
            problems.append(f"{market} has flows but no prices (it should not be traded)")

    # Connection limits and exclusivity, on the totals over both markets.
    charge, discharge = c1 + c2, d1 + d2
    excess = charge - params.max_charge_mw
    if excess.max() > tolerance:
        problems.append(f"charge exceeds {params.max_charge_mw} MW ({_worst(excess)} over)")
    excess = discharge - params.max_discharge_mw
    if excess.max() > tolerance:
        problems.append(f"discharge exceeds {params.max_discharge_mw} MW ({_worst(excess)} over)")
    overlap = np.minimum(charge, discharge)
    max_overlap = float(overlap.max())
    if max_overlap > tolerance:
        problems.append(f"charges and discharges simultaneously ({_worst(overlap)} MW)")

    # Energy balance, rebuilt from the flows alone, and the capacity limits.
    stored_per_step = (1 - params.charge_loss) * _DT * charge
    delivered_per_step = _DT / (1 - params.discharge_loss) * discharge
    expected_soc = soc_start_mwh + np.cumsum(stored_per_step - delivered_per_step)
    balance_error = float(np.max(np.abs(expected_soc - soc)))
    if balance_error > tolerance:
        problems.append(f"stored energy does not follow the flows (off by {balance_error:.6g} MWh)")
    if soc.max() > params.capacity_mwh + tolerance:
        problems.append(f"stored energy exceeds the {params.capacity_mwh} MWh capacity")

    # Profit, recomputed from prices and flows. An hourly price covers both half-hours.
    profit = 0.0
    if p1 is not None:
        profit += _DT * float(np.sum(p1 * (d1 - c1)))
    if p2 is not None:
        profit += _DT * float(np.sum(np.repeat(p2, 2) * (d2 - c2)))
    if not math.isclose(plan.profit_gbp, profit, rel_tol=1e-9, abs_tol=tolerance):
        problems.append(
            f"reported profit {plan.profit_gbp:.6f} differs from recomputed {profit:.6f}"
        )

    return ValidationReport(tuple(problems), balance_error, max_overlap, profit)


def _broken(message: str) -> ValidationReport:
    """A report for a plan too malformed to check further."""
    return ValidationReport((message,), math.nan, math.nan, math.nan)


def _worst(values: np.ndarray) -> str:
    """Describe the largest entry and where it is, for the violation messages."""
    index = int(np.argmax(values))
    return f"worst {values[index]:.6g} at half-hour {index}"
