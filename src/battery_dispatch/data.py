"""Loading and aligning the two market price series."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MARKET_1_SHEET = "Half-hourly data"
MARKET_2_SHEET = "Hourly data"
STEP = pd.Timedelta(minutes=30)


def load_prices(path: str | Path) -> pd.DataFrame:
    """Load both markets onto one regular half-hourly grid.

    Returns a frame indexed by a clean 30-minute ``DatetimeIndex`` with columns
    ``price_m1`` (half-hourly price) and ``price_m2`` (hourly price repeated for
    both half-hours of its hour), both in GBP/MWh.

    Market 1 has 48 rows on every day, but its timestamps are corrupted on the
    spring clock-change day of each year (an hour skipped, then repeated), so
    joining the sheets on their timestamps would mis-align prices. The sheets are
    therefore aligned by row position and a clean index is rebuilt.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Price file not found: {path}. Put the two Aurora workbooks in the data/ folder."
        )
    m1 = pd.read_excel(path, sheet_name=MARKET_1_SHEET, index_col=0).iloc[:, 0]
    m2 = pd.read_excel(path, sheet_name=MARKET_2_SHEET, index_col=0).iloc[:, 0]
    return align_markets(m1, m2)


def align_markets(m1: pd.Series, m2: pd.Series) -> pd.DataFrame:
    """Align a half-hourly and an hourly series by position."""
    if len(m1) != 2 * len(m2):
        raise ValueError(
            f"Market 1 has {len(m1)} rows but Market 2 has {len(m2)}; "
            "expected exactly two half-hours per hour."
        )
    if m1.isna().any() or m2.isna().any():
        raise ValueError("Price data contains missing values")

    start = pd.Timestamp(m2.index[0]).round("min")
    if pd.Timestamp(m1.index[0]).round("min") != start:
        raise ValueError("Markets do not start at the same time")

    irregular = int((pd.Series(m1.index).diff().dropna() != STEP).sum())
    if irregular:
        logger.warning(
            "Market 1 has %d irregular timestamp steps (clock-change artefacts); "
            "labels are ignored and the markets are aligned by row position.",
            irregular,
        )

    index = pd.date_range(start, periods=len(m1), freq=STEP, name="time")
    return pd.DataFrame(
        {
            "price_m1": m1.to_numpy(dtype=float),
            "price_m2": np.repeat(m2.to_numpy(dtype=float), 2),
        },
        index=index,
    )


def validate_alignment(prices: pd.DataFrame, min_correlation: float = 0.95) -> float:
    """Check that the two markets are aligned: aligned markets are strongly correlated.

    Shifting one market by an hour drops the correlation of hourly mean prices
    from ~0.98 to ~0.91 in this data set, so 0.95 separates the two cases.
    """
    hourly_m1 = prices["price_m1"].to_numpy().reshape(-1, 2).mean(axis=1)
    hourly_m2 = prices["price_m2"].to_numpy()[::2]
    corr = float(np.corrcoef(hourly_m1, hourly_m2)[0, 1])
    if corr < min_correlation:
        raise ValueError(f"Markets look mis-aligned: hourly correlation is only {corr:.3f}")
    return corr
