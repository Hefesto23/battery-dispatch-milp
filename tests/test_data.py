import numpy as np
import pandas as pd
import pytest

from battery_dispatch.data import align_markets, validate_alignment


def _series(index, values):
    return pd.Series(values, index=pd.DatetimeIndex(index))


def test_hourly_price_applies_to_both_half_hours():
    m1 = _series(pd.date_range("2020-01-01", periods=4, freq="30min"), [1, 2, 3, 4])
    m2 = _series(pd.date_range("2020-01-01", periods=2, freq="h"), [10, 20])
    out = align_markets(m1, m2)
    assert out["price_m2"].tolist() == [10, 10, 20, 20]
    assert out["price_m1"].tolist() == [1, 2, 3, 4]
    assert out.index.is_monotonic_increasing and out.index.is_unique


def test_corrupted_market_1_labels_do_not_break_alignment():
    # Same pattern as the real file on a spring clock change: an hour skipped, then repeated.
    labels = [
        "2020-03-29 00:00",
        "2020-03-29 00:30",
        "2020-03-29 02:00",
        "2020-03-29 02:30",
        "2020-03-29 02:00",
        "2020-03-29 02:30",
        "2020-03-29 03:00",
        "2020-03-29 03:30",
    ]
    m1 = _series(labels, np.arange(8.0))
    m2 = _series(pd.date_range("2020-03-29", periods=4, freq="h"), [0.0, 1.0, 2.0, 3.0])
    out = align_markets(m1, m2)
    steps = out.index.to_series().diff().dropna()
    assert out.index.is_unique and (steps == pd.Timedelta("30min")).all()
    assert out["price_m1"].tolist() == list(range(8))  # row order preserved
    assert out["price_m2"].tolist() == [0, 0, 1, 1, 2, 2, 3, 3]


def test_length_mismatch_is_rejected():
    m1 = _series(pd.date_range("2020-01-01", periods=3, freq="30min"), [1, 2, 3])
    m2 = _series(pd.date_range("2020-01-01", periods=2, freq="h"), [1, 2])
    with pytest.raises(ValueError, match="two half-hours"):
        align_markets(m1, m2)


def test_alignment_check_detects_a_shifted_market():
    rng = np.random.default_rng(0)
    hourly = np.sin(np.arange(24 * 60) * 2 * np.pi / 24) + 0.3 * rng.standard_normal(24 * 60)
    aligned = pd.DataFrame({"price_m1": np.repeat(hourly, 2), "price_m2": np.repeat(hourly, 2)})
    assert validate_alignment(aligned) > 0.95
    shifted = aligned.assign(price_m2=np.roll(aligned["price_m2"].to_numpy(), 6))  # 3 h off
    with pytest.raises(ValueError, match="mis-aligned"):
        validate_alignment(shifted)
