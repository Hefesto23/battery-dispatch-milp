"""Command-line interface: run the dispatch over the price history and write the results.

Usage::

    battery-dispatch                                  # all the data, results/ folder
    battery-dispatch --start 2019-01-01 --end 2019-12-31
    battery-dispatch --wear-cost 25 --output results/wear25
    python -m battery_dispatch --help

The pipeline is: load prices -> pick the period -> rolling-horizon optimisation ->
independent validation of the plan -> economics -> files and a printed report.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from battery_dispatch.data import load_prices, validate_alignment
from battery_dispatch.economics import EconomicSummary, summarise
from battery_dispatch.model import Dispatch
from battery_dispatch.params import BatteryParams, EconomicParams
from battery_dispatch.rolling import STEPS_PER_DAY, run_rolling
from battery_dispatch.validate import ValidationReport, validate_dispatch

logger = logging.getLogger(__name__)

DEFAULT_PARAMS = Path("data/attachment_1.xlsx")
DEFAULT_PRICES = Path("data/attachment_2.xlsx")
DEFAULT_OUTPUT = Path("results")
DEFAULT_LOOKAHEAD_HOURS = 24
ONE_DAY = pd.Timedelta(days=1)


@dataclass(frozen=True)
class RunResult:
    """Everything one run produces; the printed report and the files are built from this."""

    prices: pd.DataFrame  # the period that was optimised, half-hourly, columns price_m1/price_m2
    plan: Dispatch
    validation: ValidationReport
    summary: EconomicSummary
    lookahead_hours: int
    wear_cost_gbp_per_mwh: float = 0.0


def run(
    prices: pd.DataFrame,
    battery: BatteryParams,
    economics: EconomicParams,
    *,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    lookahead_hours: int = DEFAULT_LOOKAHEAD_HOURS,
    wear_cost_gbp_per_mwh: float = 0.0,
) -> RunResult:
    """Optimise, validate and summarise. This is the whole model, without any file handling."""
    if lookahead_hours < 0:
        raise ValueError(f"lookahead_hours must be >= 0, got {lookahead_hours}")
    if not (math.isfinite(wear_cost_gbp_per_mwh) and wear_cost_gbp_per_mwh >= 0):
        raise ValueError(f"wear_cost_gbp_per_mwh must be >= 0, got {wear_cost_gbp_per_mwh}")
    period = select_period(prices, start, end)

    # The model takes plain arrays: Market 2 has one price per hour, Market 1 one per half-hour.
    prices_m1 = period["price_m1"].to_numpy()
    prices_m2 = period["price_m2"].to_numpy()[::2]
    years = period.index.year.to_numpy()

    logger.info(
        "Optimising %d days (%s to %s), %d h of lookahead, wear cost £%g/MWh",
        len(period) // STEPS_PER_DAY,
        period.index[0].date(),
        period.index[-1].date(),
        lookahead_hours,
        wear_cost_gbp_per_mwh,
    )
    plan = run_rolling(
        prices_m1,
        prices_m2,
        battery,
        lookahead_steps=2 * lookahead_hours,
        wear_cost_gbp_per_mwh=wear_cost_gbp_per_mwh,
    )

    # A second, independent implementation of the rules. A broken plan stops the run here.
    validation = validate_dispatch(plan, prices_m1, prices_m2, battery)
    validation.raise_if_invalid()

    summary = summarise(plan, prices_m1, prices_m2, years, battery, economics)
    return RunResult(period, plan, validation, summary, lookahead_hours, wear_cost_gbp_per_mwh)


def select_period(
    prices: pd.DataFrame, start: pd.Timestamp | None, end: pd.Timestamp | None
) -> pd.DataFrame:
    """Rows from the start of day ``start`` to the end of day ``end`` (both inclusive).

    ``None`` means the first or last day of the data. The optimiser works in whole days, so a
    period that does not hold complete days is an error rather than something to guess at.
    """
    first = prices.index[0].normalize() if start is None else start.normalize()
    last = prices.index[-1].normalize() if end is None else end.normalize()
    if first > last:
        raise ValueError(f"--start {first.date()} is after --end {last.date()}")

    period = prices[(prices.index >= first) & (prices.index < last + ONE_DAY)]
    if period.empty:
        raise ValueError(
            f"No prices between {first.date()} and {last.date()}; "
            f"the data covers {prices.index[0].date()} to {prices.index[-1].date()}"
        )
    if len(period) % STEPS_PER_DAY != 0 or period.index[0].time() != pd.Timestamp(0).time():
        raise ValueError(
            "The period must consist of whole days; the data covers "
            f"{prices.index[0]} to {prices.index[-1]}"
        )
    return period


# --- Output ---------------------------------------------------------------------------------


def write_results(result: RunResult, output_dir: Path) -> list[Path]:
    """Write ``dispatch.csv``, ``yearly.csv`` and ``summary.json``; return their paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        output_dir / "dispatch.csv",
        output_dir / "yearly.csv",
        output_dir / "summary.json",
    ]
    _dispatch_table(result).to_csv(paths[0])
    _yearly_table(result.summary).to_csv(paths[1], index=False)
    paths[2].write_text(json.dumps(_summary_dict(result), indent=2) + "\n", encoding="utf-8")
    return paths


def _dispatch_table(result: RunResult) -> pd.DataFrame:
    """One row per half-hour: prices, power in each market, and the stored energy."""
    plan = result.plan

    def clean(values: np.ndarray) -> np.ndarray:
        # Rounding away solver noise (1e-12) also turns "-0.0" into "0.0" in the file.
        return np.round(values, 9) + 0.0

    table = result.prices.copy()
    table["charge_m1_mw"] = clean(plan.charge_m1_mw)
    table["discharge_m1_mw"] = clean(plan.discharge_m1_mw)
    table["charge_m2_mw"] = clean(plan.charge_m2_mw)
    table["discharge_m2_mw"] = clean(plan.discharge_m2_mw)
    table["charge_mw"] = clean(plan.charge_mw)
    table["discharge_mw"] = clean(plan.discharge_mw)
    table["soc_mwh"] = clean(plan.soc_mwh)
    return table


def _yearly_table(summary: EconomicSummary) -> pd.DataFrame:
    """One row per calendar year."""
    return pd.DataFrame(
        {
            "year": y.year,
            "coverage": y.coverage,
            "revenue_m1_gbp": y.revenue_m1_gbp,
            "revenue_m2_gbp": y.revenue_m2_gbp,
            "revenue_gbp": y.revenue_gbp,
            "fixed_cost_gbp": y.fixed_cost_gbp,
            "net_profit_gbp": y.net_profit_gbp,
            "cycles": y.cycles,
        }
        for y in summary.years
    )


def _summary_dict(result: RunResult) -> dict[str, object]:
    """The headline numbers. Infinity is not valid JSON, so it is written as null."""
    s, v = result.summary, result.validation
    values = {
        "period_start": str(result.prices.index[0].date()),
        "period_end": str(result.prices.index[-1].date()),
        "days": len(result.prices) // STEPS_PER_DAY,
        "lookahead_hours": result.lookahead_hours,
        "wear_cost_gbp_per_mwh": result.wear_cost_gbp_per_mwh,
        "total_revenue_gbp": sum(y.revenue_gbp for y in s.years),
        "revenue_per_year_gbp": s.revenue_per_year_gbp,
        "net_profit_per_year_gbp": s.net_profit_per_year_gbp,
        "cycles_per_year": s.cycles_per_year,
        "years_to_cycle_limit": s.years_to_cycle_limit,
        "lifetime_years": s.lifetime_years,
        "payback_years": s.payback_years,
        "lifetime_net_value_gbp": s.lifetime_net_value_gbp,
        "capacity_retained": s.capacity_retained,
        "validation_ok": v.ok,
        "max_balance_error_mwh": v.max_balance_error_mwh,
        "max_overlap_mw": v.max_overlap_mw,
    }
    return {
        k: (None if isinstance(x, float) and not math.isfinite(x) else x) for k, x in values.items()
    }


def format_report(result: RunResult) -> str:
    """The text printed at the end of a run."""
    s, v = result.summary, result.validation
    payback = "never" if math.isinf(s.payback_years) else f"{s.payback_years:.1f} years"
    lines = [
        f"Period: {result.prices.index[0].date()} to {result.prices.index[-1].date()} "
        f"({len(result.prices) // STEPS_PER_DAY} days, {result.lookahead_hours} h lookahead, "
        f"wear cost £{result.wear_cost_gbp_per_mwh:g}/MWh)",
        "",
        f"{'year':>6} {'revenue':>12} {'fixed cost':>12} {'net profit':>12} {'cycles':>8}",
    ]
    for y in s.years:
        lines.append(
            f"{y.year:>6} {y.revenue_gbp:>12,.0f} {y.fixed_cost_gbp:>12,.0f} "
            f"{y.net_profit_gbp:>12,.0f} {y.cycles:>8,.0f}"
        )
    lines += [
        "",
        f"Revenue per year:        £{s.revenue_per_year_gbp:,.0f}",
        f"Net profit per year:     £{s.net_profit_per_year_gbp:,.0f}  (after fixed costs)",
        f"Cycles per year:         {s.cycles_per_year:,.0f}",
        f"Cycle limit reached in:  {s.years_to_cycle_limit:.1f} years",
        f"Battery lifetime:        {s.lifetime_years:.1f} years",
        f"Payback of the capex:    {payback}",
        f"Lifetime net value:      £{s.lifetime_net_value_gbp:,.0f}  (undiscounted, after capex)",
        f"Capacity at end of life: {s.capacity_retained:.1%}",
        "",
        f"Validation: {'OK' if v.ok else 'FAILED'} "
        f"(energy balance error {v.max_balance_error_mwh:.1e} MWh, "
        f"simultaneous charge/discharge {v.max_overlap_mw:.1e} MW)",
    ]
    return "\n".join(lines)


# --- Command line ---------------------------------------------------------------------------


def _date(text: str) -> pd.Timestamp:
    try:
        return pd.Timestamp(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"not a date (use YYYY-MM-DD): {text!r}") from error


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="battery-dispatch",
        description=(
            "Profit-maximising dispatch of a battery trading in two electricity markets. "
            "Runs a rolling-horizon optimisation day by day over the price history and writes "
            "the plan and its economics to the output folder."
        ),
    )
    parser.add_argument(
        "--params",
        type=Path,
        default=DEFAULT_PARAMS,
        help="workbook with the battery and cost parameters (default: %(default)s)",
    )
    parser.add_argument(
        "--prices",
        type=Path,
        default=DEFAULT_PRICES,
        help="workbook with the two price sheets (default: %(default)s)",
    )
    parser.add_argument(
        "--start", type=_date, help="first day to optimise, YYYY-MM-DD (default: first day)"
    )
    parser.add_argument(
        "--end", type=_date, help="last day to optimise, inclusive, YYYY-MM-DD (default: last day)"
    )
    parser.add_argument(
        "--lookahead-hours",
        type=int,
        default=DEFAULT_LOOKAHEAD_HOURS,
        help="hours of future prices the optimiser sees beyond each day (default: %(default)s)",
    )
    parser.add_argument(
        "--wear-cost",
        type=float,
        default=0.0,
        metavar="GBP_PER_MWH",
        help=(
            "cost per MWh taken out of the storage, charged in the optimisation so that only "
            "trades worth the wear are made; capex / (cycle limit * capacity) is 25 with the "
            "workbook values (default: %(default)s, wear ignored)"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="folder for dispatch.csv, yearly.csv and summary.json (default: %(default)s)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run from the command line. Returns the exit code: 0 on success, 1 on a reported error."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        battery = BatteryParams.from_excel(args.params)
        economics = EconomicParams.from_excel(args.params)
        prices = load_prices(args.prices)
        logger.info("Markets aligned, hourly correlation %.3f", validate_alignment(prices))
        result = run(
            prices,
            battery,
            economics,
            start=args.start,
            end=args.end,
            lookahead_hours=args.lookahead_hours,
            wear_cost_gbp_per_mwh=args.wear_cost,
        )
        paths = write_results(result, args.output)
    except (FileNotFoundError, ValueError) as error:
        # Expected problems (bad file, bad dates, invalid plan) get a message, not a traceback.
        logger.error("error: %s", error)
        return 1

    print(format_report(result))
    print("\nWritten: " + ", ".join(str(p) for p in paths))
    return 0
