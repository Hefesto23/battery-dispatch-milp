"""Money and wear: turn a dispatch plan into revenue, cycles and net profit per year.

Definitions used here:

* **Revenue** is what the plan earns in the two markets: price times energy sold minus price
  times energy bought, each half-hour. Market 2 prices are hourly and cover both half-hours.
* **Cycle**: one cycle is a full capacity's worth of energy passing through the storage, and
  partial cycles add up. It is counted on the energy *taken out of the storage* (what is
  delivered to the grid plus the discharge losses), divided by the nominal capacity.
* **Net profit** is revenue minus the fixed operating cost. The capex is not charged to a
  year; it enters the payback time and the lifetime value instead.
* **Years** are calendar years. A year that is only partly covered by the data (a shorter
  run) has its fixed cost prorated, and the "per year" figures are annualised.

Wear is only reported, not fed back into the dispatch: the battery is assumed to keep its
nominal capacity while the plan is made.
"""

from __future__ import annotations

import calendar
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from battery_dispatch.model import HALF_HOUR, Dispatch
from battery_dispatch.params import BatteryParams, EconomicParams
from battery_dispatch.rolling import STEPS_PER_DAY


@dataclass(frozen=True)
class YearSummary:
    """Results for one calendar year."""

    year: int
    coverage: float  # share of the calendar year that the data covers (1.0 for a full year)
    revenue_m1_gbp: float
    revenue_m2_gbp: float
    cycles: float
    fixed_cost_gbp: float

    @property
    def revenue_gbp(self) -> float:
        return self.revenue_m1_gbp + self.revenue_m2_gbp

    @property
    def net_profit_gbp(self) -> float:
        return self.revenue_gbp - self.fixed_cost_gbp


@dataclass(frozen=True)
class EconomicSummary:
    """Per-year results and the figures that follow from them."""

    years: tuple[YearSummary, ...]
    revenue_per_year_gbp: float  # annualised average
    net_profit_per_year_gbp: float  # annualised average, after the fixed cost, before capex
    cycles_per_year: float  # annualised average
    years_to_cycle_limit: float  # how long the cycle budget lasts at this rate
    lifetime_years: float  # the shorter of the calendar life and the cycle budget
    payback_years: float  # capex divided by the net profit per year; inf if never
    lifetime_net_value_gbp: float  # net profit over the lifetime minus capex, undiscounted
    capacity_retained: float  # share of the storage volume left after the period of the data


def summarise(
    plan: Dispatch,
    prices_m1: Sequence[float] | None,
    prices_m2: Sequence[float] | None,
    years: Sequence[int],
    battery: BatteryParams,
    economics: EconomicParams,
) -> EconomicSummary:
    """Revenue, cycles and net profit for a dispatch plan, by calendar year.

    Args:
        plan: The dispatch; arrays have one entry per half-hour.
        prices_m1: Market 1 prices (one per half-hour) or ``None`` if it was not traded.
        prices_m2: Market 2 prices (one per *hour*) or ``None`` if it was not traded.
        years: The calendar year of each half-hour, same length as the plan.
        battery: Technical parameters (the discharge loss and capacity define a cycle).
        economics: Capex, fixed cost, lifetime and degradation.
    """
    c1 = np.asarray(plan.charge_m1_mw, dtype=float)
    d1 = np.asarray(plan.discharge_m1_mw, dtype=float)
    c2 = np.asarray(plan.charge_m2_mw, dtype=float)
    d2 = np.asarray(plan.discharge_m2_mw, dtype=float)
    year_of = np.asarray(years, dtype=int)
    n = len(c1)
    if n == 0:
        raise ValueError("The plan is empty")
    if len(year_of) != n:
        raise ValueError(f"years has {len(year_of)} entries for a plan of {n} half-hours")
    if prices_m1 is not None and len(prices_m1) != n:
        raise ValueError(f"Market 1 has {len(prices_m1)} prices for a plan of {n} half-hours")
    if prices_m2 is not None and 2 * len(prices_m2) != n:
        raise ValueError(f"Market 2 has {len(prices_m2)} prices for a plan of {n} half-hours")

    # Money and storage throughput of every half-hour; the yearly figures just add them up.
    money_m1 = np.zeros(n)
    money_m2 = np.zeros(n)
    if prices_m1 is not None:
        money_m1 = HALF_HOUR * np.asarray(prices_m1, dtype=float) * (d1 - c1)
    if prices_m2 is not None:
        money_m2 = HALF_HOUR * np.repeat(np.asarray(prices_m2, dtype=float), 2) * (d2 - c2)
    taken_from_storage_mwh = HALF_HOUR * (d1 + d2) / battery.discharge_efficiency
    cycles = taken_from_storage_mwh / battery.capacity_mwh

    summaries = []
    for year in np.unique(year_of):
        in_year = year_of == year
        days = 366 if calendar.isleap(int(year)) else 365
        coverage = float(in_year.sum()) / (STEPS_PER_DAY * days)
        summaries.append(
            YearSummary(
                year=int(year),
                coverage=coverage,
                revenue_m1_gbp=float(money_m1[in_year].sum()),
                revenue_m2_gbp=float(money_m2[in_year].sum()),
                cycles=float(cycles[in_year].sum()),
                fixed_cost_gbp=economics.fixed_cost_gbp_per_year * coverage,
            )
        )

    covered_years = sum(s.coverage for s in summaries)
    total_cycles = sum(s.cycles for s in summaries)
    revenue_per_year = sum(s.revenue_gbp for s in summaries) / covered_years
    net_per_year = sum(s.net_profit_gbp for s in summaries) / covered_years
    cycles_per_year = total_cycles / covered_years

    years_to_limit = (
        economics.lifetime_cycles / cycles_per_year if cycles_per_year > 0 else math.inf
    )
    lifetime = min(economics.lifetime_years, years_to_limit)
    return EconomicSummary(
        years=tuple(summaries),
        revenue_per_year_gbp=revenue_per_year,
        net_profit_per_year_gbp=net_per_year,
        cycles_per_year=cycles_per_year,
        years_to_cycle_limit=years_to_limit,
        lifetime_years=lifetime,
        payback_years=economics.capex_gbp / net_per_year if net_per_year > 0 else math.inf,
        lifetime_net_value_gbp=net_per_year * lifetime - economics.capex_gbp,
        capacity_retained=1.0 - economics.degradation_per_cycle * total_cycles,
    )
