"""Battery technical parameters, read from the parameter workbook."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# Row label in the workbook -> field name in BatteryParams
_LABELS = {
    "Max charging rate": "max_charge_mw",
    "Max discharging rate": "max_discharge_mw",
    "Max storage volume": "capacity_mwh",
    "Battery charging efficiency": "charge_loss",
    "Battery discharging efficiency": "discharge_loss",
}


@dataclass(frozen=True)
class BatteryParams:
    """Battery specification.

    Power limits are measured at the grid connection. The workbook calls the last
    two fields "efficiency" but they are *losses*: the fraction of energy lost on
    the way in (charge_loss) and on the way out (discharge_loss).
    """

    max_charge_mw: float
    max_discharge_mw: float
    capacity_mwh: float
    charge_loss: float
    discharge_loss: float

    def __post_init__(self) -> None:
        for name in ("max_charge_mw", "max_discharge_mw", "capacity_mwh"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("charge_loss", "discharge_loss"):
            if not 0 <= getattr(self, name) < 1:
                raise ValueError(f"{name} must be in [0, 1)")

    @property
    def charge_efficiency(self) -> float:
        """Energy stored per unit of energy imported from the grid."""
        return 1.0 - self.charge_loss

    @property
    def discharge_efficiency(self) -> float:
        """Energy delivered to the grid per unit of energy taken from storage."""
        return 1.0 - self.discharge_loss

    @classmethod
    def from_excel(cls, path: str | Path) -> BatteryParams:
        """Read the parameter workbook, failing with a clear message if it is wrong."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Parameter file not found: {path}. "
                "Put the two Aurora workbooks in the data/ folder."
            )
        raw = pd.read_excel(path)
        values = dict(zip(raw.iloc[:, 0], raw["Values"], strict=True))
        missing = set(_LABELS) - set(values)
        if missing:
            raise ValueError(f"{path} is missing rows: {sorted(missing)}")
        return cls(**{field: float(values[label]) for label, field in _LABELS.items()})
