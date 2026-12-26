"""Historical OHLCV loading and strict candle validation."""

from datetime import timedelta
from pathlib import Path
from urllib.error import HTTPError, URLError
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from .errors import ResearchInputError
from .legacy_qif import download

COLUMNS = ["open", "high", "low", "close", "volume"]
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "market.csv"


def validate_candles(d, interval):
    """Validate regular candles indexed by UTC open time. Never fill gaps."""
    if d.empty:
        raise ResearchInputError("No market candles available for this experiment.")
    if not isinstance(d.index, pd.DatetimeIndex) or d.index.hasnans:
        raise ResearchInputError("Candles must have valid timestamps.")
    if d.index.has_duplicates:
        raise ResearchInputError("Duplicate candle timestamps.")
    if not d.index.is_monotonic_increasing:
        raise ResearchInputError("Candles must be in chronological order.")
    if not (d.index == d.index.floor(f"{interval}min")).all():
        raise ResearchInputError("Candle timestamps are not aligned to the selected interval.")
    if not (d.index.to_series().diff().dropna() == pd.Timedelta(minutes=interval)).all():
        raise ResearchInputError(f"Expected contiguous {interval}-minute candles; missing intervals detected.")
    if not set(COLUMNS).issubset(d.columns):
        raise ResearchInputError("Market data must contain open, high, low, close and volume.")
    try:
        d = d[COLUMNS].apply(pd.to_numeric).astype(float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ResearchInputError("OHLCV values must be numeric.") from exc
    if not np.isfinite(d.to_numpy()).all():
        raise ResearchInputError("OHLCV values must be finite; missing or infinite values detected.")
    if (d[COLUMNS[:4]] <= 0).any().any() or (d.volume < 0).any():
        raise ResearchInputError("Prices must be positive and volume must be nonnegative.")
    if (d.high < d[["open", "close", "low"]].max(axis=1)).any() or (
        d.low > d[["open", "close", "high"]].min(axis=1)
    ).any():
        raise ResearchInputError("Invalid OHLCV: high/low must contain the open and close.")
    return d


def load(start, days, interval, local=False, symbol="BTCUSDT"):
    """Read a complete archive window or the whole user-supplied minute CSV."""
    if interval not in (1, 5, 15, 60):
        raise ResearchInputError("Choose a supported candle interval: 1, 5, 15 or 60 minutes.")
    if not local:
        # Daily archives are historical UTC days, not today's partly open session.
        start_day = pd.Timestamp(start).date()
        if start_day + timedelta(days=days) > pd.Timestamp.now(tz="UTC").date():
            raise ResearchInputError("Choose completed historical UTC days for the archive.")
    try:
        d = pd.read_csv(DATA_PATH) if local else download(start, days, symbol)
    except FileNotFoundError as exc:
        raise ResearchInputError("Local data file missing; place market.csv inside the data folder.") from exc
    except HTTPError as exc:
        if exc.code == 404:
            raise ResearchInputError("Archive unavailable for a requested date or asset. Try an earlier historical period.") from exc
        raise ResearchInputError("Market archive temporarily unavailable; try again later.") from exc
    except (URLError, TimeoutError) as exc:
        raise ResearchInputError("Market archive could not be reached; try again later.") from exc
    except (BadZipFile, pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeError) as exc:
        raise ResearchInputError("Market data could not be read as a valid OHLCV file.") from exc
    if d.empty:
        raise ResearchInputError("No market candles available for this experiment.")
    if "time" not in d.columns:
        raise ResearchInputError("Market data must include a time column.")
    try:
        if pd.api.types.is_numeric_dtype(d.time):
            v = float(d.time.iloc[0])
            unit = "us" if v > 1e14 else "ms" if v > 1e11 else "s"
            d["time"] = pd.to_datetime(d.time, unit=unit, utc=True)
        else:
            d["time"] = pd.to_datetime(d.time, utc=True)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ResearchInputError("Invalid candle timestamps; supply UTC dates or Unix timestamps.") from exc
    d = validate_candles(d.set_index("time").sort_index(), 1)
    if d.index[-1] + pd.Timedelta(minutes=1) > pd.Timestamp.now(tz="UTC"):
        raise ResearchInputError("Market data contains an unclosed candle.")
    if not local:
        beginning = pd.Timestamp(start_day, tz="UTC")
        end = beginning + pd.Timedelta(days=days)
        if d.index[0] != beginning or d.index[-1] + pd.Timedelta(minutes=1) != end:
            raise ResearchInputError("The market archive does not contain the complete requested UTC date range.")
    g = d.resample(f"{interval}min")
    aggregated = g.agg(dict(open="first", high="max", low="min", close="last", volume="sum"))
    # A local file may start/end mid-interval. Retain only complete buckets.
    return validate_candles(aggregated[g.size() == interval], interval)
