"""Battery parameters, read from the parameter workbook.

``BatteryParams`` holds what the dispatch model needs (power, capacity, losses).
``EconomicParams`` holds what costs and wear need (capex, lifetime, degradation). Both come
from the same workbook but are kept apart, so the optimiser never sees a price tag.
"""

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

# Row label in the workbook -> field name in EconomicParams
_ECONOMIC_LABELS = {
    "Lifetime (1)": "lifetime_years",
    "Lifetime (2)": "lifetime_cycles",
    "Storage volume degradation rate": "degradation_pct_per_cycle",
    "Capex": "capex_gbp",
    "Fixed Operational Costs": "fixed_cost_gbp_per_year",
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
        return cls(**_read_values(path, _LABELS))


@dataclass(frozen=True)
class EconomicParams:
    """Costs and wear of the battery.

    ``degradation_pct_per_cycle`` is kept exactly as the workbook gives it, in *percent*
    (0.001 means 0.001%, not 0.001); use ``degradation_per_cycle`` for the fraction.
    A cycle is a full capacity's worth of energy passing through the storage, and partial
    cycles add up.
    """

    lifetime_years: float
    lifetime_cycles: float
    degradation_pct_per_cycle: float
    capex_gbp: float
    fixed_cost_gbp_per_year: float

    def __post_init__(self) -> None:
        for name in ("lifetime_years", "lifetime_cycles"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("capex_gbp", "fixed_cost_gbp_per_year"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")
        if not 0 <= self.degradation_pct_per_cycle < 100:
            raise ValueError("degradation_pct_per_cycle must be in [0, 100)")

    @property
    def degradation_per_cycle(self) -> float:
        """Fraction of the storage volume lost per cycle (0.001% is 1e-5)."""
        return self.degradation_pct_per_cycle / 100.0

    @classmethod
    def from_excel(cls, path: str | Path) -> EconomicParams:
        """Read the parameter workbook, failing with a clear message if it is wrong."""
        return cls(**_read_values(path, _ECONOMIC_LABELS))


def _read_values(path: str | Path, labels: dict[str, str]) -> dict[str, float]:
    """Read the rows named in ``labels`` from the workbook, as ``{field name: value}``."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Parameter file not found: {path}. Put the two Aurora workbooks in the data/ folder."
        )
    raw = pd.read_excel(path)
    values = dict(zip(raw.iloc[:, 0], raw["Values"], strict=True))
    missing = set(labels) - set(values)
    if missing:
        raise ValueError(f"{path} is missing rows: {sorted(missing)}")
    return {field: float(values[label]) for label, field in labels.items()}
