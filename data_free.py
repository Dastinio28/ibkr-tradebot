"""Free historical bars via Yahoo Finance — no IBKR, no 2FA, works unattended.
Used by the backtest lab. Cached as parquet so re-runs are instant."""
from __future__ import annotations
from pathlib import Path

import pandas as pd
import yfinance as yf

CACHE = Path(__file__).parent / "data_cache"

# Yahoo caps intraday history; daily/weekly go back years.
_PERIOD = {"1d": "15y", "1wk": "20y", "1h": "720d", "60m": "720d",
           "30m": "58d", "15m": "58d", "5m": "58d"}


def load(symbol: str, interval: str = "1d", force: bool = False) -> pd.DataFrame:
    """Return OHLCV as columns time/open/high/low/close/volume."""
    CACHE.mkdir(exist_ok=True)
    key = symbol.replace("/", "_").replace("^", "_").replace("=", "_")
    f = CACHE / f"{key}__{interval}.parquet"
    if f.exists() and not force:
        return pd.read_parquet(f)

    df = None
    for attempt in range(3):
        try:
            df = yf.download(symbol, period=_PERIOD.get(interval, "5y"), interval=interval,
                             auto_adjust=False, progress=False, threads=False, timeout=30)
        except Exception:
            df = None
        if df is not None and not df.empty:
            break
    if df is None or df.empty:
        raise RuntimeError(f"aucune donnée Yahoo pour {symbol} {interval} (3 essais)")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    tcol = "datetime" if "datetime" in df.columns else ("date" if "date" in df.columns else df.columns[0])
    out = (pd.DataFrame({
        "time": pd.to_datetime(df[tcol]),
        "open": df["open"].astype(float), "high": df["high"].astype(float),
        "low": df["low"].astype(float), "close": df["close"].astype(float),
        "volume": df["volume"].astype(float) if "volume" in df else 0.0,
    }).dropna().drop_duplicates("time").reset_index(drop=True))
    out.to_parquet(f)
    return out
