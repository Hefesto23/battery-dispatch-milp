"""Dispatch optimisation over one window (mixed-integer linear programme).

The battery trades in two markets at the same time:

* Market 1 settles every half-hour, so its power can change every half-hour.
* Market 2 settles every hour, so its power is *one* commitment that holds for both
  half-hours of the hour.

Decision variables for a window of ``n`` half-hours (``h = n / 2`` hours). Power is in MW
at the grid connection, energy in MWh:

* ``c1[t]``, ``d1[t]``: Market 1 charge and discharge, one per half-hour
* ``c2[k]``, ``d2[k]``: Market 2 charge and discharge, one per hour
* ``s[t]``: energy stored at the end of each half-hour
* ``u[t]``: binary, 1 if the battery may charge in half-hour ``t`` and 0 if it may discharge

The total power in half-hour ``t`` is ``c1[t] + c2[hour(t)]`` (charge) and
``d1[t] + d2[hour(t)]`` (discharge). That total, not each market, is what the battery
limits apply to: the two markets share one 2 MW connection.

Why the binary: a battery cannot charge and discharge at the same time. Without ``u`` the
optimiser finds two tricks that look profitable on paper but are physically impossible:

* buy in one market and sell in the other in the same half-hour, earning the price
  difference without storing any energy;
* at a negative price with a full battery, import and export at once so that the round-trip
  losses "burn" the energy, getting paid to throw energy away.

The constraints ``charge <= max_charge * u`` and ``discharge <= max_discharge * (1 - u)``
close both: when ``u = 1`` the discharge is forced to zero, and when ``u = 0`` the charge is.
The connection limits are the tightest possible big-M values.

Wear cost (optional, off by default): the battery has a budget of cycles, so every MWh taken
out of the storage uses up part of the capex. ``wear_cost_gbp_per_mwh`` charges that in the
objective, per MWh *taken from storage* (delivered energy plus the discharge loss), which is
the same quantity a cycle is counted on. A trade is then made only if its margin beats the
wear it causes. The cost only steers the plan; the reported profit is still market money.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from battery_dispatch.params import BatteryParams

HALF_HOUR = 0.5  # hours
HOUR = 1.0  # hours
_NOISE = 1e-9  # solver round-off below this is reported as zero
_MIP_GAP = 1e-6  # accept a plan within 0.0001% of the proven optimum


@dataclass(frozen=True)
class Dispatch:
    """Battery decisions, one entry per half-hour.

    Power is at the grid connection, split by market; the Market 2 arrays repeat the hourly
    commitment in both half-hours of the hour. ``charge_mw`` and ``discharge_mw`` add the two
    markets up.
    """

    charge_m1_mw: np.ndarray
    discharge_m1_mw: np.ndarray
    charge_m2_mw: np.ndarray
    discharge_m2_mw: np.ndarray
    soc_mwh: np.ndarray  # energy stored at the end of each half-hour
    profit_gbp: float  # market money only, without any wear cost

    @property
    def charge_mw(self) -> np.ndarray:
        return self.charge_m1_mw + self.charge_m2_mw

    @property
    def discharge_mw(self) -> np.ndarray:
        return self.discharge_m1_mw + self.discharge_m2_mw


class SolverError(RuntimeError):
    """Raised when the optimiser does not return an optimal solution."""


def market_revenue(
    plan: Dispatch, prices_m1: Sequence[float] | None, prices_m2: Sequence[float] | None
) -> tuple[np.ndarray, np.ndarray]:
    """Money earned in each half-hour in Market 1 and in Market 2: price × (sold − bought).

    An hourly Market 2 price applies to both half-hours of its hour. A market without prices
    (``None``) earns nothing.
    """
    n = len(plan.charge_m1_mw)
    money_m1, money_m2 = np.zeros(n), np.zeros(n)
    if prices_m1 is not None:
        p1 = np.asarray(prices_m1, dtype=float)
        money_m1 = HALF_HOUR * p1 * (plan.discharge_m1_mw - plan.charge_m1_mw)
    if prices_m2 is not None:
        p2 = np.repeat(np.asarray(prices_m2, dtype=float), 2)
        money_m2 = HALF_HOUR * p2 * (plan.discharge_m2_mw - plan.charge_m2_mw)
    return money_m1, money_m2


def solve_dispatch(
    prices_m1: Sequence[float] | None,
    prices_m2: Sequence[float] | None,
    soc_start_mwh: float,
    params: BatteryParams,
    *,
    forbid_simultaneous: bool = True,
    wear_cost_gbp_per_mwh: float = 0.0,
) -> Dispatch:
    """Maximise profit over one window, knowing every price in advance (perfect foresight).

    Args:
        prices_m1: Market 1 prices in GBP/MWh, one per half-hour, or ``None`` to skip it.
        prices_m2: Market 2 prices in GBP/MWh, one per *hour*, or ``None`` to skip it.
            The window must start on the hour, so ``len(prices_m1) == 2 * len(prices_m2)``.
        soc_start_mwh: Energy stored at the start of the window.
        params: Battery specification.
        forbid_simultaneous: Forbid charging and discharging in the same half-hour. Always
            leave this on; it exists so the tests can show what goes wrong without it.
        wear_cost_gbp_per_mwh: Cost charged in the objective per MWh taken out of the
            storage. Zero (the default) ignores wear. ``profit_gbp`` excludes it.
    """
    p1, p2, n = check_prices(prices_m1, prices_m2)
    if not 0 <= soc_start_mwh <= params.capacity_mwh + _NOISE:
        raise ValueError(
            f"soc_start_mwh must be in [0, {params.capacity_mwh}], got {soc_start_mwh}"
        )
    if not (np.isfinite(wear_cost_gbp_per_mwh) and wear_cost_gbp_per_mwh >= 0):
        raise ValueError(f"wear_cost_gbp_per_mwh must be >= 0, got {wear_cost_gbp_per_mwh}")

    hours = (n + 1) // 2
    eta_c, eta_d = params.charge_efficiency, params.discharge_efficiency
    price_m1 = np.zeros(n) if p1 is None else p1
    price_m2 = np.zeros(hours) if p2 is None else p2

    # Variable layout: x = [c1 (n) | d1 (n) | c2 (hours) | d2 (hours) | s (n) | u (n)]
    c1, d1 = slice(0, n), slice(n, 2 * n)
    c2, d2 = slice(2 * n, 2 * n + hours), slice(2 * n + hours, 2 * n + 2 * hours)
    soc = slice(2 * n + 2 * hours, 3 * n + 2 * hours)
    size = 4 * n + 2 * hours

    # Objective (minimise): buying costs money, selling earns it. A Market 2 decision
    # trades one full hour of energy, a Market 1 decision half an hour. Wear is charged on
    # the energy a discharge takes out of the storage: delivered energy / eta_d.
    wear = wear_cost_gbp_per_mwh / eta_d
    cost = np.concatenate(
        [
            price_m1 * HALF_HOUR,
            (wear - price_m1) * HALF_HOUR,
            price_m2 * HOUR,
            (wear - price_m2) * HOUR,
            np.zeros(n),
            np.zeros(n),
        ]
    )

    # hour_of[t, k] = 1 when half-hour t belongs to hour k: copies an hourly decision
    # into both of its half-hours.
    hour_of = sparse.csr_matrix((np.ones(n), (np.arange(n), np.arange(n) // 2)), shape=(n, hours))
    identity = sparse.identity(n, format="csr")
    previous = sparse.diags([-np.ones(n - 1)], [-1], shape=(n, n), format="csr")
    no_half_hours = sparse.csr_matrix((n, n))
    no_hours = sparse.csr_matrix((n, hours))

    # Energy balance, one row per half-hour:
    #   s[t] - s[t-1] - eta_c*dt*(charge total) + dt/eta_d*(discharge total) = 0
    balance = sparse.hstack(
        [
            -eta_c * HALF_HOUR * identity,
            HALF_HOUR / eta_d * identity,
            -eta_c * HALF_HOUR * hour_of,
            HALF_HOUR / eta_d * hour_of,
            identity + previous,
            no_half_hours,
        ],
        format="csr",
    )
    rhs = np.zeros(n)
    rhs[0] = soc_start_mwh  # the first row has no s[t-1]: it equals the starting energy

    # Connection limits on the total of both markets in each half-hour. With the binary:
    #   charge_total    - max_charge * u <= 0
    #   discharge_total + max_discharge * u <= max_discharge
    # Without it these are plain limits: u has no coefficient and is fixed at zero.
    if forbid_simultaneous:
        charge_link, charge_cap = -params.max_charge_mw, 0.0
        discharge_link, discharge_cap = params.max_discharge_mw, params.max_discharge_mw
    else:
        charge_link, charge_cap = 0.0, params.max_charge_mw
        discharge_link, discharge_cap = 0.0, params.max_discharge_mw
    charge_total = sparse.hstack(
        [identity, no_half_hours, hour_of, no_hours, no_half_hours, charge_link * identity],
        format="csr",
    )
    discharge_total = sparse.hstack(
        [no_half_hours, identity, no_hours, hour_of, no_half_hours, discharge_link * identity],
        format="csr",
    )

    constraints = [
        LinearConstraint(balance, rhs, rhs),
        LinearConstraint(charge_total, -np.inf, charge_cap),
        LinearConstraint(discharge_total, -np.inf, discharge_cap),
    ]

    # A market that is not traded has its variables fixed at zero.
    m1_on, m2_on = p1 is not None, p2 is not None
    upper = np.concatenate(
        [
            np.full(n, params.max_charge_mw if m1_on else 0.0),
            np.full(n, params.max_discharge_mw if m1_on else 0.0),
            np.full(hours, params.max_charge_mw if m2_on else 0.0),
            np.full(hours, params.max_discharge_mw if m2_on else 0.0),
            np.full(n, params.capacity_mwh),
            np.full(n, 1.0 if forbid_simultaneous else 0.0),
        ]
    )
    integrality = np.zeros(size)
    if forbid_simultaneous:
        integrality[size - n :] = 1  # u is binary: integer between 0 and 1

    result = milp(
        c=cost,
        constraints=constraints,
        bounds=Bounds(np.zeros(size), upper),
        integrality=integrality,
        options={"mip_rel_gap": _MIP_GAP},
    )
    if result.status != 0:
        raise SolverError(f"Optimiser did not find an optimal plan: {result.message}")

    x = result.x
    wear_paid = wear * (HALF_HOUR * x[d1].sum() + HOUR * x[d2].sum())
    return Dispatch(
        charge_m1_mw=_clean(x[c1]),
        discharge_m1_mw=_clean(x[d1]),
        charge_m2_mw=np.repeat(_clean(x[c2]), 2)[:n],
        discharge_m2_mw=np.repeat(_clean(x[d2]), 2)[:n],
        soc_mwh=np.clip(x[soc], 0.0, params.capacity_mwh),
        profit_gbp=float(-result.fun + wear_paid),  # market money only, without the wear
    )


def check_prices(
    prices_m1: Sequence[float] | None, prices_m2: Sequence[float] | None
) -> tuple[np.ndarray | None, np.ndarray | None, int]:
    """Validate the prices of one or both markets; return them as arrays and the half-hours."""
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
    return p1, p2, n


def _clean(power_mw: np.ndarray) -> np.ndarray:
    """Replace solver round-off (tiny or slightly negative values) by exact zeros."""
    return np.where(power_mw < _NOISE, 0.0, power_mw)
