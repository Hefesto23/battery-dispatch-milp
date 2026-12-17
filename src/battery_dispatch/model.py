"""Single-window dispatch optimisation (linear programme).

Variables for ``n`` half-hours: charge ``c[t]`` and discharge ``d[t]`` in MW, and the
energy stored at the end of each half-hour ``s[t]`` in MWh.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from battery_dispatch.params import BatteryParams

HALF_HOUR = 0.5  # hours


@dataclass(frozen=True)
class Dispatch:
    """Optimal decisions for one window, one entry per half-hour."""

    charge_mw: np.ndarray
    discharge_mw: np.ndarray
    soc_mwh: np.ndarray  # energy stored at the end of each half-hour
    profit_gbp: float


class SolverError(RuntimeError):
    """Raised when the optimiser does not return an optimal solution."""


def solve_market_1(prices: np.ndarray, soc_start_mwh: float, params: BatteryParams) -> Dispatch:
    """Maximise profit trading only in Market 1, knowing every price in advance."""
    price = np.asarray(prices, dtype=float)
    n = len(price)
    eta_c, eta_d = params.charge_efficiency, params.discharge_efficiency

    # Variable layout: x = [c (n) | d (n) | s (n)]
    # Objective (minimise): buying costs money, selling earns it.
    cost = np.concatenate([price * HALF_HOUR, -price * HALF_HOUR, np.zeros(n)])

    # Energy balance, one row per half-hour:  s[t] - s[t-1] - eta_c*dt*c[t] + dt/eta_d*d[t] = 0
    identity = sparse.identity(n, format="csr")
    previous = sparse.diags([-np.ones(n - 1)], [-1], shape=(n, n), format="csr")
    balance = sparse.hstack(
        [-eta_c * HALF_HOUR * identity, HALF_HOUR / eta_d * identity, identity + previous],
        format="csr",
    )
    rhs = np.zeros(n)
    rhs[0] = soc_start_mwh  # the first row has no s[t-1]: it equals the starting energy

    upper = np.concatenate(
        [
            np.full(n, params.max_charge_mw),
            np.full(n, params.max_discharge_mw),
            np.full(n, params.capacity_mwh),
        ]
    )
    result = milp(
        c=cost,
        constraints=LinearConstraint(balance, rhs, rhs),
        bounds=Bounds(np.zeros(3 * n), upper),
    )
    if result.status != 0:
        raise SolverError(f"Optimiser did not find an optimal plan: {result.message}")

    x = result.x
    return Dispatch(
        charge_mw=x[:n],
        discharge_mw=x[n : 2 * n],
        soc_mwh=x[2 * n :],
        profit_gbp=float(-result.fun),
    )
