import pandas as pd
import pytest

from battery_dispatch.params import BatteryParams

ROWS = [
    ("Max charging rate", 3.0),
    ("Max discharging rate", 2.5),
    ("Max storage volume", 6.0),
    ("Battery charging efficiency", 0.1),
    ("Battery discharging efficiency", 0.2),
]


def _write_workbook(tmp_path, rows):
    frame = pd.DataFrame({"": [r[0] for r in rows], "Values": [r[1] for r in rows]})
    path = tmp_path / "params.xlsx"
    frame.to_excel(path, index=False)
    return path


def test_reads_each_field_by_its_label(tmp_path):
    p = BatteryParams.from_excel(_write_workbook(tmp_path, ROWS))
    assert (p.max_charge_mw, p.max_discharge_mw, p.capacity_mwh) == (3.0, 2.5, 6.0)
    assert (p.charge_loss, p.discharge_loss) == (0.1, 0.2)


def test_row_order_does_not_matter(tmp_path):
    p = BatteryParams.from_excel(_write_workbook(tmp_path, list(reversed(ROWS))))
    assert p.capacity_mwh == 6.0


def test_losses_become_efficiencies():
    p = BatteryParams(2.0, 2.0, 4.0, charge_loss=0.1, discharge_loss=0.2)
    assert p.charge_efficiency == pytest.approx(0.9)
    assert p.discharge_efficiency == pytest.approx(0.8)


def test_missing_row_names_the_row(tmp_path):
    with pytest.raises(ValueError, match="Max storage volume"):
        BatteryParams.from_excel(_write_workbook(tmp_path, ROWS[:2] + ROWS[3:]))


def test_missing_file_says_where_to_put_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="data/"):
        BatteryParams.from_excel(tmp_path / "nope.xlsx")


@pytest.mark.parametrize(
    "kwargs",
    [{"capacity_mwh": 0.0}, {"charge_loss": 1.0}, {"discharge_loss": -0.1}],
)
def test_invalid_values_are_rejected(kwargs):
    base = {
        "max_charge_mw": 2.0,
        "max_discharge_mw": 2.0,
        "capacity_mwh": 4.0,
        "charge_loss": 0.05,
        "discharge_loss": 0.05,
    }
    with pytest.raises(ValueError):
        BatteryParams(**{**base, **kwargs})
