"""Command-line interface: run the dispatch over the price history and write the results.

The pipeline is: load prices -> pick the period -> rolling-horizon optimisation ->
independent validation of the plan -> economics -> files and a printed report.
Run ``battery-dispatch --help`` for the options.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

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


@dataclass(frozen=True)
class RunResult:
    """Everything one run produces; the printed report and the files are built from this."""

    prices: pd.DataFrame  # the period that was optimised, half-hourly, columns price_m1/price_m2
    plan: Dispatch
    validation: ValidationReport
    summary: EconomicSummary
    lookahead_hours: int
    wear_cost_gbp_per_mwh: float


def run(
    prices: pd.DataFrame,
    battery: BatteryParams,
    economics: EconomicParams,
    *,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    lookahead_hours: int = DEFAULT_LOOKAHEAD_HOURS,
    wear_cost_gbp_per_mwh: float = 0.0,
    progress: Callable[[int, int], None] | None = None,
) -> RunResult:
    """Optimise, validate and summarise. This is the whole model, without any file handling.

    ``progress(done, total)`` is called after each optimised day, e.g. to draw a progress bar.
    """
    if lookahead_hours < 0:
        raise ValueError(f"lookahead_hours must be >= 0, got {lookahead_hours}")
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
        progress=progress,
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

    period = prices[(prices.index >= first) & (prices.index < last + pd.Timedelta(days=1))]
    if period.empty:
        raise ValueError(
            f"No prices between {first.date()} and {last.date()}; "
            f"the data covers {prices.index[0].date()} to {prices.index[-1].date()}"
        )
    if len(period) % STEPS_PER_DAY != 0 or period.index[0] != period.index[0].normalize():
        raise ValueError(
            "The period must consist of whole days; the data covers "
            f"{prices.index[0]} to {prices.index[-1]}"
        )
    return period


# --- Output ---------------------------------------------------------------------------------


def write_results(result: RunResult, output_dir: Path) -> list[Path]:
    """Write ``dispatch.csv``, ``yearly.csv`` and ``summary.json``; return their paths.

    Lines end in LF on every OS, so the same run gives byte-identical files anywhere.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    dispatch, yearly, summary = (
        output_dir / name for name in ("dispatch.csv", "yearly.csv", "summary.json")
    )
    _dispatch_table(result).to_csv(dispatch, lineterminator="\n")
    _yearly_table(result.summary).to_csv(yearly, index=False, lineterminator="\n")
    text = json.dumps(_summary_dict(result), indent=2) + "\n"
    summary.write_text(text, encoding="utf-8", newline="\n")
    return [dispatch, yearly, summary]


def _dispatch_table(result: RunResult) -> pd.DataFrame:
    """One row per half-hour: prices, power in each market and in total, and the stored energy."""
    table = result.prices.copy()
    for column in (
        "charge_m1_mw",
        "discharge_m1_mw",
        "charge_m2_mw",
        "discharge_m2_mw",
        "charge_mw",
        "discharge_mw",
        "soc_mwh",
    ):
        # Rounding away solver noise (1e-12) also turns "-0.0" into "0.0" in the file.
        table[column] = np.round(getattr(result.plan, column), 9) + 0.0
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


REPORT_WIDTH = 72


def format_report(result: RunResult, written: Sequence[Path] = ()) -> str:
    """The text printed at the end of a run, with the ``written`` files at the bottom."""
    s, v = result.summary, result.validation
    days = len(result.prices) // STEPS_PER_DAY
    first, last = result.prices.index[0].date(), result.prices.index[-1].date()

    def section(title: str) -> list[str]:
        return ["", f"  {title} " + "─" * (REPORT_WIDTH - len(title) - 3)]

    def row(label: str, value: str, note: str = "") -> str:
        return f"  {label:<22}{value:>12}   {note}".rstrip()

    payback_note = ""
    if not math.isinf(s.payback_years):
        within = s.payback_years <= s.lifetime_years
        payback_note = "within the lifetime" if within else "longer than the lifetime"
    overlap = "no simultaneous flows" if v.max_overlap_mw == 0 else "SIMULTANEOUS FLOWS"

    lines = [
        "═" * REPORT_WIDTH,
        f"  BATTERY DISPATCH   {first} to {last} ({days:,} days)",
        f"  {result.lookahead_hours} h lookahead · wear cost £{result.wear_cost_gbp_per_mwh:g}/MWh",
        "═" * REPORT_WIDTH,
        *section("By year"),
        f"  {'Year':<6}{'Revenue':>12}{'Fixed cost':>13}{'Net profit':>13}{'Cycles':>9}",
    ]
    for y in s.years:
        lines.append(
            f"  {y.year:<6}{_gbp(y.revenue_gbp):>12}{_gbp(y.fixed_cost_gbp):>13}"
            f"{_gbp(y.net_profit_gbp):>13}{y.cycles:>9,.0f}"
        )
    lines += [
        *section("Per year"),
        row("Revenue", _gbp(s.revenue_per_year_gbp)),
        row("Net profit", _gbp(s.net_profit_per_year_gbp)),
        row("Cycles", f"{s.cycles_per_year:,.0f}"),
        *section("Lifetime"),
        row("Battery lifetime", _years(s.lifetime_years)),
        row("Payback of the capex", _years(s.payback_years), payback_note),
        row("Lifetime net value", _gbp(s.lifetime_net_value_gbp), "undiscounted"),
        row("Capacity left", f"{s.capacity_retained:.1%}"),
        "",
        f"  Validation: {'OK' if v.ok else 'FAILED'} "
        f"(balance error {v.max_balance_error_mwh:.1e} MWh, {overlap})",
    ]
    if written:
        folder = Path(written[0]).parent.as_posix()
        lines.append(f"  Results in {folder}/: " + ", ".join(Path(p).name for p in written))
    lines += ["═" * REPORT_WIDTH]
    return "\n".join(lines)


def _gbp(amount: float) -> str:
    """Money for the report: £1,234 and -£1,234, not £-1,234."""
    rounded = round(amount)
    return f"-£{-rounded:,}" if rounded < 0 else f"£{rounded:,}"


def _years(value: float) -> str:
    return "never" if math.isinf(value) else f"{value:.1f} years"


# --- Command line ---------------------------------------------------------------------------

_EXAMPLES = """\
examples:
  battery-dispatch
  battery-dispatch -s 2019-01-01 -e 2019-12-31 -o scratch/2019
  battery-dispatch --wear-cost 11 -o scratch/wear11
"""


def _date(text: str) -> pd.Timestamp:
    try:
        return pd.Timestamp(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"not a date (use YYYY-MM-DD): {text!r}") from error


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="battery-dispatch",
        description="Optimise a battery trading in two electricity markets, day by day.",
        epilog=_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,  # keeps the examples' layout
    )
    # String defaults go through ``type`` like typed values, and print with forward slashes.
    files = parser.add_argument_group("input")
    files.add_argument(
        "--params",
        type=Path,
        default=DEFAULT_PARAMS.as_posix(),
        metavar="FILE",
        help="battery and cost parameters (default: %(default)s)",
    )
    files.add_argument(
        "--prices",
        type=Path,
        default=DEFAULT_PRICES.as_posix(),
        metavar="FILE",
        help="price workbook (default: %(default)s)",
    )

    period = parser.add_argument_group("period")
    period.add_argument("-s", "--start", type=_date, metavar="DATE", help="first day, YYYY-MM-DD")
    period.add_argument("-e", "--end", type=_date, metavar="DATE", help="last day, inclusive")

    model = parser.add_argument_group("model")
    model.add_argument(
        "--lookahead-hours",
        type=int,
        default=DEFAULT_LOOKAHEAD_HOURS,
        metavar="HOURS",
        help="hours seen beyond each day (default: %(default)s)",
    )
    model.add_argument(
        "--wear-cost",
        type=float,
        default=0.0,
        metavar="GBP",
        help="£ per MWh taken out of the storage (default: %(default)g)",
    )

    output = parser.add_argument_group("output")
    output.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT.as_posix(),
        metavar="FOLDER",
        help="folder for the result files (default: %(default)s)",
    )
    return parser


class _ProgressBar:
    """One self-updating line on a terminal: a bar, the days done and the time left."""

    WIDTH = 30

    def __init__(self, stream: TextIO) -> None:
        self.stream = stream
        self.started = time.monotonic()

    def __call__(self, done: int, total: int) -> None:
        elapsed = time.monotonic() - self.started
        filled = self.WIDTH * done // total
        bar = "█" * filled + "░" * (self.WIDTH - filled)
        if done < total:
            status = f"day {done:,} of {total:,}, {_clock(elapsed / done * (total - done))} left"
        else:
            status = f"{total:,} days in {_clock(elapsed)}"
        # The trailing spaces wipe out the end of a longer status from the previous update.
        self.stream.write(f"\r  {bar} {status}    " + ("\n" if done == total else ""))
        self.stream.flush()


def _clock(seconds: float) -> str:
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes}:{seconds:02d}"


def _use_utf8(*streams: TextIO) -> None:
    """Print £ and the box lines on Windows, whose console and pipes use an old code page."""
    for stream in streams:
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError, OSError):
            pass  # not a plain text stream (a test may have replaced it): leave it alone


def main(argv: Sequence[str] | None = None) -> int:
    """Run from the command line. Returns the exit code: 0 on success, 1 on a reported error."""
    _use_utf8(sys.stdout, sys.stderr)
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # Progress goes to stderr, and only on a terminal: a log file gets no bar characters.
    progress = _ProgressBar(sys.stderr) if sys.stderr.isatty() else None
    try:
        logger.info("Reading %s and %s", args.params.as_posix(), args.prices.as_posix())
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
            progress=progress,
        )
        paths = write_results(result, args.output)
    except (FileNotFoundError, ValueError) as error:
        # Expected problems (bad file, bad dates, invalid plan) get a message, not a traceback.
        logger.error("error: %s", error)
        return 1

    print()
    print(format_report(result, paths))
    return 0
