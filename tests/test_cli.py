"""Tests for the command line: period selection, the whole pipeline, files and error handling.

The pipeline tests use a small synthetic price workbook (a few days with a daily price cycle)
so they run in about a second. The real three-year run is done by hand, not in the tests.
"""

import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from battery_dispatch.cli import (
    _gbp,
    _ProgressBar,
    build_parser,
    format_report,
    main,
    run,
    select_period,
)
from battery_dispatch.data import load_prices

# The real parameter workbook is part of the repo, so the tests can use it directly.
PARAMS = Path(__file__).resolve().parent.parent / "data" / "attachment_1.xlsx"


def _write_prices(path, days, amplitude=30.0):
    """Write a price workbook in the layout of the Aurora file, starting on 2018-01-01.

    Prices follow a daily cycle: cheap at night, expensive in the evening, so a battery has
    something to do. Market 1 is the same cycle with a small half-hourly wobble.
    A small ``amplitude`` gives a spread too thin to pay for the 10% round-trip loss.
    """
    half_hours = pd.date_range("2018-01-01", periods=48 * days, freq="30min")
    hours = pd.date_range("2018-01-01", periods=24 * days, freq="h")
    hour_of_day = np.asarray(hours.hour)
    hourly = 50 + amplitude * np.sin((hour_of_day - 12) / 24 * 2 * np.pi)
    wobble = np.where(np.arange(len(half_hours)) % 2 == 0, 1.0, -1.0)
    half_hourly = np.repeat(hourly, 2) + wobble * amplitude / 30
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"price": half_hourly}, index=half_hours).to_excel(
            writer, sheet_name="Half-hourly data"
        )
        pd.DataFrame({"price": hourly}, index=hours).to_excel(writer, sheet_name="Hourly data")
    return path


@pytest.fixture
def prices_file(tmp_path):
    return _write_prices(tmp_path / "prices.xlsx", days=4)


@pytest.fixture
def prices(prices_file):
    return load_prices(prices_file)


@pytest.fixture
def result(prices, params, economics):
    """The default run over the four synthetic days."""
    return run(prices, params, economics)


def _main(prices_file, output, *options):
    """Run the command line on the real parameters and the given prices."""
    files = ["--params", str(PARAMS), "--prices", str(prices_file), "--output", str(output)]
    return main([*files, *options])


# --- select_period --------------------------------------------------------------------------


def test_period_includes_both_end_days(prices):
    """--start and --end are whole days and both are inclusive."""
    period = select_period(prices, pd.Timestamp("2018-01-02"), pd.Timestamp("2018-01-03"))
    assert len(period) == 96
    assert period.index[0] == pd.Timestamp("2018-01-02 00:00")
    assert period.index[-1] == pd.Timestamp("2018-01-03 23:30")


def test_period_defaults_to_all_the_data(prices):
    """With no dates, everything is used."""
    assert len(select_period(prices, None, None)) == len(prices)


def test_a_time_of_day_in_the_date_is_ignored(prices):
    """ "2018-01-02 15:00" means the day 2018-01-02, so the period still has whole days."""
    period = select_period(prices, pd.Timestamp("2018-01-02 15:00"), None)
    assert period.index[0] == pd.Timestamp("2018-01-02 00:00")


@pytest.mark.parametrize(
    ("start", "end", "message"),
    [
        ("2018-01-03", "2018-01-02", "after"),  # start after end
        ("2019-01-01", "2019-01-05", "No prices"),  # outside the data
    ],
)
def test_bad_periods_are_rejected(prices, start, end, message):
    """Reversed or empty periods fail with a message that says what is wrong."""
    with pytest.raises(ValueError, match=message):
        select_period(prices, pd.Timestamp(start), pd.Timestamp(end))


def test_data_that_does_not_hold_whole_days_is_rejected(prices):
    """The optimiser works in days; a half day of data is refused, not silently trimmed."""
    with pytest.raises(ValueError, match="whole days"):
        select_period(prices.iloc[:-10], None, None)


# --- run (the pipeline without files) -------------------------------------------------------


def test_run_returns_a_validated_profitable_plan(result, prices):
    """On a price cycle with a wide spread the battery earns money, and the plan is valid."""
    assert result.validation.ok
    assert result.plan.profit_gbp > 0
    assert len(result.plan.soc_mwh) == len(prices)
    # Revenue in the summary is the profit of the plan, counted a second way.
    total_revenue = sum(y.revenue_gbp for y in result.summary.years)
    assert total_revenue == pytest.approx(result.plan.profit_gbp)


def test_run_only_optimises_the_period_asked_for(prices, params, economics):
    """Two days out of four means two days of decisions."""
    result = run(prices, params, economics, start=pd.Timestamp("2018-01-03"))
    assert len(result.plan.soc_mwh) == 96


def test_a_negative_lookahead_is_rejected(prices, params, economics):
    """Fail early with the name of the argument."""
    with pytest.raises(ValueError, match="lookahead_hours"):
        run(prices, params, economics, lookahead_hours=-1)


def test_the_report_has_the_headline_numbers(result):
    """The text report mentions the figures a reader looks for first."""
    report = format_report(result)
    for expected in ["Net profit", "Cycles", "Payback", "Validation"]:
        assert expected in report
    validation_row = next(line for line in report.splitlines() if "Validation" in line)
    assert "OK" in validation_row


def test_the_report_is_framed_and_lists_the_files_written(result, tmp_path):
    """A rule above and below, and the written files inside the frame, at the bottom."""
    report = format_report(result, [tmp_path / "dispatch.csv", tmp_path / "summary.json"])
    lines = report.splitlines()
    assert lines[0] == lines[-1] == "═" * 72
    assert lines[-2] == f"  Results in {tmp_path.as_posix()}/: dispatch.csv, summary.json"


# --- main (command line, files) -------------------------------------------------------------


def test_main_writes_the_three_result_files(prices_file, tmp_path, capsys):
    """A normal run exits 0, prints the report and writes dispatch, yearly and summary."""
    out = tmp_path / "out"
    assert _main(prices_file, out) == 0
    assert "Net profit" in capsys.readouterr().out
    dispatch = pd.read_csv(out / "dispatch.csv", index_col="time", parse_dates=True)
    assert len(dispatch) == 4 * 48
    for column in ["price_m1", "price_m2", "charge_m1_mw", "discharge_m2_mw", "soc_mwh"]:
        assert column in dispatch.columns
    assert (out / "yearly.csv").exists()
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["validation_ok"] is True
    assert summary["days"] == 4
    # LF on every OS, so a rerun on Windows matches the committed results byte for byte.
    for name in ["dispatch.csv", "yearly.csv", "summary.json"]:
        assert b"\r" not in (out / name).read_bytes()


def test_main_respects_start_and_end(prices_file, tmp_path):
    """--start and --end reach the optimiser: 2 of the 4 days are written."""
    out = tmp_path / "out"
    assert _main(prices_file, out, "--start", "2018-01-02", "--end", "2018-01-03") == 0
    assert len(pd.read_csv(out / "dispatch.csv")) == 2 * 48


def test_main_creates_the_output_folder(prices_file, tmp_path):
    """A folder that does not exist yet (even a nested one) is created."""
    out = tmp_path / "a" / "b"
    assert _main(prices_file, out) == 0
    assert (out / "summary.json").exists()


def test_a_battery_that_never_pays_back_writes_valid_json(tmp_path):
    """With a price spread thinner than the losses nothing is earned: payback is infinite.

    JSON has no infinity, so the file must say null (and still be loadable by any parser).
    """
    flat = _write_prices(tmp_path / "flat.xlsx", days=3, amplitude=1.0)
    out = tmp_path / "out"
    assert _main(flat, out) == 0
    text = (out / "summary.json").read_text(encoding="utf-8")
    assert "Infinity" not in text
    assert json.loads(text)["payback_years"] is None


def test_a_missing_file_gives_a_message_not_a_traceback(tmp_path, capsys, caplog):
    """The user gets a one-line error and a non-zero exit code."""
    assert _main(tmp_path / "nope.xlsx", tmp_path) == 1
    assert "Price file not found" in caplog.text
    assert capsys.readouterr().out == ""  # nothing is printed as if it had worked


def test_bad_dates_are_reported_by_the_parser(capsys):
    """argparse rejects a malformed date with its usual usage message (exit code 2)."""
    with pytest.raises(SystemExit) as error:
        main(["--start", "not-a-date"])
    assert error.value.code == 2
    assert "YYYY-MM-DD" in capsys.readouterr().err


def test_help_lists_the_options(capsys):
    """--help works and documents every option."""
    with pytest.raises(SystemExit) as error:
        main(["--help"])
    assert error.value.code == 0
    text = capsys.readouterr().out
    options = ["--params", "--prices", "--start", "--end", "--lookahead-hours", "--wear-cost"]
    for option in [*options, "--output", "-o", "examples:"]:
        assert option in text


def test_defaults_point_at_the_files_in_data_and_results():
    """With no arguments the program looks in data/ and writes to results/."""
    args = build_parser().parse_args([])
    assert args.params == Path("data/attachment_1.xlsx")
    assert args.prices == Path("data/attachment_2.xlsx")
    assert args.output == Path("results")
    assert args.lookahead_hours == 24
    assert args.wear_cost == 0.0


def test_python_dash_m_works():
    """``python -m battery_dispatch`` is wired up (this also checks the package is installed)."""
    done = subprocess.run(
        [sys.executable, "-m", "battery_dispatch", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0
    assert "--lookahead-hours" in done.stdout


# --- Wear cost ------------------------------------------------------------------------------


def test_wear_cost_defaults_to_ignoring_wear(result, prices, params, economics):
    """The default run must be the plain profit-maximising one, as before the option existed."""
    explicit = run(prices, params, economics, wear_cost_gbp_per_mwh=0.0)
    assert result.wear_cost_gbp_per_mwh == 0.0
    assert result.plan.profit_gbp == pytest.approx(explicit.plan.profit_gbp)


def test_wear_cost_reaches_the_optimiser(result, prices, params, economics):
    """Wear below every margin changes nothing; wear above every margin stops all trading."""
    # These synthetic prices (19 to 81) leave a margin of about £50 per MWh out of the storage,
    # so £25 of wear is worth paying and £10,000 is not.
    modest = run(prices, params, economics, wear_cost_gbp_per_mwh=25.0)
    huge = run(prices, params, economics, wear_cost_gbp_per_mwh=10_000.0)

    assert modest.plan.profit_gbp == pytest.approx(result.plan.profit_gbp)
    assert modest.validation.ok
    assert huge.plan.discharge_mw.sum() == pytest.approx(0.0)
    assert huge.summary.cycles_per_year == pytest.approx(0.0)


def test_main_records_the_wear_cost_in_the_summary(prices_file, tmp_path, capsys):
    """--wear-cost is passed on, shown in the report and written to summary.json."""
    out = tmp_path / "out"
    assert _main(prices_file, out, "--wear-cost", "25") == 0
    assert "wear cost £25/MWh" in capsys.readouterr().out
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["wear_cost_gbp_per_mwh"] == pytest.approx(25.0)


@pytest.mark.parametrize("bad", ["-1", "nan", "inf"])
def test_an_invalid_wear_cost_gives_a_message_not_a_traceback(prices_file, tmp_path, caplog, bad):
    """Negative or non-finite wear is reported as an error with exit code 1."""
    assert _main(prices_file, tmp_path, f"--wear-cost={bad}") == 1
    assert "wear_cost_gbp_per_mwh" in caplog.text


# --- Presentation ---------------------------------------------------------------------------


def test_money_in_the_report_puts_the_minus_before_the_pound():
    """-£59,785 reads as a loss; £-59,785 is easy to misread."""
    assert _gbp(-59_785.4) == "-£59,785"
    assert _gbp(1_374.0) == "£1,374"
    assert _gbp(-0.4) == "£0"  # no "-£0" for an amount that rounds to nothing


def test_the_progress_bar_counts_days_and_ends_its_line():
    """The bar rewrites one line while it runs and leaves a finished line behind."""
    stream = io.StringIO()
    bar = _ProgressBar(stream)
    bar(1, 4)
    bar(4, 4)
    text = stream.getvalue()
    assert "day 1 of 4" in text
    assert "4 days in" in text
    assert "█" in text
    assert text.endswith("\n")
