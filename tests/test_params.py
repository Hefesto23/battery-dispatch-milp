"""Tests for the parameter classes: reading the workbook and validating the values.

Two kinds of workbook are used:

* small synthetic ones, written to a temporary folder with values that differ from the real
  ones (3.0 MW, 6.0 MWh, ...), so that a test can tell which row ended up in which field;
* the real exercise workbook in ``data/``, which guards the actual numbers of the exercise.
"""

from dataclasses import FrozenInstanceError
from pathlib import Path

import pandas as pd
import pytest

from battery_dispatch.params import BatteryParams, EconomicParams

# The real workbook supplied by Aurora, two folders up from this file: <repo>/data/.
WORKBOOK = Path(__file__).resolve().parent.parent / "data" / "attachment_1.xlsx"

# Synthetic rows. The values are deliberately different from each other and from the exercise.
ROWS = [
    ("Max charging rate", 3.0),
    ("Max discharging rate", 2.5),
    ("Max storage volume", 6.0),
    ("Battery charging efficiency", 0.1),  # a *loss*, despite the label
    ("Battery discharging efficiency", 0.2),  # a *loss*, despite the label
]
ECONOMIC_ROWS = [
    ("Lifetime (1)", 12.0),
    ("Lifetime (2)", 6000.0),
    ("Storage volume degradation rate", 0.002),  # in percent, as in the real workbook
    ("Capex", 750_000.0),
    ("Fixed Operational Costs", 7_500.0),
]

# A valid set of economic values, used as the base for the "one bad value" tests.
GOOD_ECONOMICS = {
    "lifetime_years": 10.0,
    "lifetime_cycles": 5000.0,
    "degradation_pct_per_cycle": 0.001,
    "capex_gbp": 500_000.0,
    "fixed_cost_gbp_per_year": 5_000.0,
}
# The same for the battery.
GOOD_BATTERY = {
    "max_charge_mw": 2.0,
    "max_discharge_mw": 2.0,
    "capacity_mwh": 4.0,
    "charge_loss": 0.05,
    "discharge_loss": 0.05,
}


def _write_workbook(tmp_path, rows):
    """Write ``rows`` in the layout of the real workbook and return its path.

    The first column holds the labels and has no header, which pandas reads back as
    "Unnamed: 0", exactly as in the exercise file. The real file also has "Units" and
    "Description" columns; the reader only needs the labels and the "Values" column.
    """
    frame = pd.DataFrame({"": [r[0] for r in rows], "Values": [r[1] for r in rows]})
    path = tmp_path / "params.xlsx"
    frame.to_excel(path, index=False)
    return path


# --- BatteryParams: reading the workbook ----------------------------------------------------


def test_reads_each_field_by_its_label(tmp_path):
    """Each row goes into the field its label names, not into the field at its position."""
    p = BatteryParams.from_excel(_write_workbook(tmp_path, ROWS))
    assert (p.max_charge_mw, p.max_discharge_mw, p.capacity_mwh) == (3.0, 2.5, 6.0)
    assert (p.charge_loss, p.discharge_loss) == (0.1, 0.2)


def test_row_order_does_not_matter(tmp_path):
    """Rows are found by label, so reordering the workbook cannot swap two values."""
    p = BatteryParams.from_excel(_write_workbook(tmp_path, list(reversed(ROWS))))
    assert p.capacity_mwh == 6.0
    assert p.max_charge_mw == 3.0


def test_rows_for_other_parameters_are_ignored(tmp_path):
    """The workbook also holds the economic rows; the battery reader must skip them."""
    p = BatteryParams.from_excel(_write_workbook(tmp_path, ROWS + ECONOMIC_ROWS))
    assert p.capacity_mwh == 6.0


def test_a_path_given_as_text_works(tmp_path):
    """The command line passes paths as text, so ``str`` must work as well as ``Path``."""
    path = _write_workbook(tmp_path, ROWS)
    assert BatteryParams.from_excel(str(path)).capacity_mwh == 6.0


def test_missing_row_names_the_row(tmp_path):
    """A workbook without a needed row fails with the name of that row, not a KeyError."""
    without_capacity = ROWS[:2] + ROWS[3:]
    with pytest.raises(ValueError, match="Max storage volume"):
        BatteryParams.from_excel(_write_workbook(tmp_path, without_capacity))


def test_an_economic_only_workbook_is_missing_the_battery_rows(tmp_path):
    """Reading the wrong table fails loudly instead of producing a half-empty battery."""
    with pytest.raises(ValueError, match="missing rows"):
        BatteryParams.from_excel(_write_workbook(tmp_path, ECONOMIC_ROWS))


def test_missing_file_says_where_to_put_it(tmp_path):
    """The error tells a person who just cloned the repo where the workbooks belong."""
    with pytest.raises(FileNotFoundError, match="data/"):
        BatteryParams.from_excel(tmp_path / "nope.xlsx")


def test_the_exercise_workbook_gives_the_exercise_battery():
    """2 MW / 4 MWh, and the 0.05 values are read as losses (95% efficiency), not as 5%."""
    battery = BatteryParams.from_excel(WORKBOOK)
    assert battery == BatteryParams(2.0, 2.0, 4.0, charge_loss=0.05, discharge_loss=0.05)
    assert battery.charge_efficiency * battery.discharge_efficiency == pytest.approx(0.9025)


# --- BatteryParams: the values themselves ---------------------------------------------------


def test_losses_become_efficiencies():
    """The workbook gives losses; the model needs the fraction that survives."""
    p = BatteryParams(2.0, 2.0, 4.0, charge_loss=0.1, discharge_loss=0.2)
    assert p.charge_efficiency == pytest.approx(0.9)
    assert p.discharge_efficiency == pytest.approx(0.8)


def test_a_lossless_battery_is_allowed():
    """Zero loss is a valid (if unrealistic) battery: the lower bound is inclusive."""
    p = BatteryParams(2.0, 2.0, 4.0, charge_loss=0.0, discharge_loss=0.0)
    assert p.charge_efficiency == 1.0
    assert p.discharge_efficiency == 1.0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_charge_mw", 0.0),  # no power at all
        ("max_discharge_mw", -1.0),
        ("capacity_mwh", 0.0),  # nowhere to store anything
        ("charge_loss", 1.0),  # all energy lost: nothing would ever be stored
        ("discharge_loss", -0.1),  # would create energy
    ],
)
def test_invalid_values_are_rejected(field, value):
    """Impossible values fail at construction, naming the offending field."""
    with pytest.raises(ValueError, match=field):
        BatteryParams(**{**GOOD_BATTERY, field: value})


def test_battery_params_cannot_be_changed_after_creation():
    """The dataclass is frozen, so no module can alter the battery another one is using."""
    battery = BatteryParams(**GOOD_BATTERY)
    with pytest.raises(FrozenInstanceError):
        battery.capacity_mwh = 10.0


# --- EconomicParams: reading the workbook ---------------------------------------------------


def test_reads_each_economic_field_by_its_label(tmp_path):
    """Same rule as for the battery: rows are matched by label, in any order."""
    path = _write_workbook(tmp_path, list(reversed(ECONOMIC_ROWS)))
    economics = EconomicParams.from_excel(path)
    assert economics == EconomicParams(
        lifetime_years=12.0,
        lifetime_cycles=6000.0,
        degradation_pct_per_cycle=0.002,
        capex_gbp=750_000.0,
        fixed_cost_gbp_per_year=7_500.0,
    )


def test_a_technical_only_workbook_is_missing_the_economic_rows(tmp_path):
    """The error names the first rows that are absent, such as Capex."""
    with pytest.raises(ValueError, match="missing rows") as error:
        EconomicParams.from_excel(_write_workbook(tmp_path, ROWS))
    assert "Capex" in str(error.value)


def test_missing_economic_file_says_where_to_put_it(tmp_path):
    """Same message as for the battery: the file is the same workbook."""
    with pytest.raises(FileNotFoundError, match="data/"):
        EconomicParams.from_excel(tmp_path / "nope.xlsx")


def test_the_exercise_workbook_gives_the_exercise_economics():
    """10 years, 5000 cycles, 0.001 % per cycle, £500k capex and £5k per year."""
    economics = EconomicParams.from_excel(WORKBOOK)
    assert economics == EconomicParams(**GOOD_ECONOMICS)


# --- EconomicParams: the values themselves --------------------------------------------------


def test_degradation_is_given_in_percent_not_as_a_fraction():
    """The workbook says "in %, not as a fraction": 0.001 means 0.001 %, which is 1e-5."""
    economics = EconomicParams(**GOOD_ECONOMICS)
    assert economics.degradation_per_cycle == pytest.approx(1e-5)
    # Over the whole 5000-cycle budget the battery loses 5% of its volume, not 5000 times more.
    assert 5000 * economics.degradation_per_cycle == pytest.approx(0.05)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("lifetime_years", 0.0),
        ("lifetime_cycles", -1.0),
        ("degradation_pct_per_cycle", -0.1),
        ("degradation_pct_per_cycle", 100.0),  # would wipe out the battery in one cycle
        ("capex_gbp", -1.0),
        ("fixed_cost_gbp_per_year", -1.0),
    ],
)
def test_invalid_economic_values_are_rejected(field, value):
    """Impossible values fail at construction, naming the offending field."""
    with pytest.raises(ValueError, match=field):
        EconomicParams(**{**GOOD_ECONOMICS, field: value})


def test_zero_costs_and_zero_degradation_are_allowed():
    """A free, non-degrading battery is a legitimate what-if for a sensitivity run."""
    economics = EconomicParams(
        lifetime_years=10.0,
        lifetime_cycles=5000.0,
        degradation_pct_per_cycle=0.0,
        capex_gbp=0.0,
        fixed_cost_gbp_per_year=0.0,
    )
    assert economics.degradation_per_cycle == 0.0


def test_economic_params_cannot_be_changed_after_creation():
    """Frozen, like BatteryParams."""
    economics = EconomicParams(**GOOD_ECONOMICS)
    with pytest.raises(FrozenInstanceError):
        economics.capex_gbp = 1.0
