"""Sanity checks for the 7 paper-based strategies added for the lab run:
decide() never returns an out-of-range target, no look-ahead crash, and the
backtester runs end-to-end in lab (fixed_risk_usd) mode for each of them."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import backtest, BtConfig                                   # noqa: E402
from strategies import (REGISTRY, TrendSma, Momentum12to1, Rsi2Connors,   # noqa: E402
                         DonchianBreakout, TurnOfMonth, LowVolTiming,
                         FiftyTwoWeekHigh)

NEW = [TrendSma, Momentum12to1, Rsi2Connors, DonchianBreakout, TurnOfMonth,
       LowVolTiming, FiftyTwoWeekHigh]


def _series(n=900, seed=1):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2019-01-01", periods=n, freq="B")
    drift = np.linspace(0, 18, n)
    price = 100 + drift + 10 * np.sin(np.arange(n) / 27.0) + np.cumsum(rng.normal(0, 0.25, n))
    price = np.maximum(price, 5.0)
    hi = price + np.abs(rng.normal(0, 0.3, n))
    lo = price - np.abs(rng.normal(0, 0.3, n))
    op = np.r_[price[0], price[:-1]]
    return pd.DataFrame(dict(time=t, open=op, high=hi, low=lo, close=price))


def test_all_registered():
    for cls in NEW:
        assert cls.name in REGISTRY and REGISTRY[cls.name] is cls


def test_decide_target_in_range_and_no_lookahead():
    df = _series()
    for cls in NEW:
        strat = cls()
        pos, entry = 0.0, None
        for i in range(strat.warmup, len(df) - 1):
            cols = ["open", "high", "low", "close"] + (["time"] if "time" in df else [])
            sub = df.iloc[: i + 1][cols]
            dec = strat.decide(sub, pos, entry)
            assert dec.target in (-1.0, 0.0, 1.0), (cls.name, dec.target)


def test_backtest_runs_in_lab_mode():
    df = _series()
    for cls in NEW:
        res = backtest(df, cls(), BtConfig(fixed_risk_usd=10.0, bpv=1.0, start_equity=1000.0))
        assert res["n_trades"] >= 0
        for t in res["trades"]:
            assert {"entry", "exit", "pnl", "units", "dir"} <= set(t)
            assert t["exit_i"] > t["entry_i"]


def test_time_column_reaches_turn_of_month():
    """Regression: core.backtest must forward the 'time' column so calendar
    seasonality strategies aren't silently stuck flat."""
    df = _series()
    res = backtest(df, TurnOfMonth(), BtConfig(fixed_risk_usd=10.0, bpv=1.0, start_equity=1000.0))
    assert res["n_trades"] > 0
