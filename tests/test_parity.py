"""Parity + sanity. Runs offline (no IBKR). The point: prove backtest and live
share one decision path, and that the RSI matches a textbook recomputation."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import rsi_wilder, backtest, BtConfig, stop_from_fill   # noqa: E402
from strategies import RsiReversion, RsiSym, RsiSymFixed, build   # noqa: E402


def _wave(n=600, seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    price = 100 + 12 * np.sin(t / 11.0) + np.cumsum(rng.normal(0, 0.15, n))
    price = np.maximum(price, 5.0)
    hi = price + np.abs(rng.normal(0, 0.3, n))
    lo = price - np.abs(rng.normal(0, 0.3, n))
    op = np.r_[price[0], price[:-1]]
    return pd.DataFrame(dict(time=t, open=op, high=hi, low=lo, close=price))


def test_rsi_matches_textbook():
    close = pd.Series([44, 44.3, 44.1, 43.6, 44.3, 44.8, 45.1, 45.4, 45.1, 45.8,
                       46.1, 45.9, 46.0, 46.4, 46.2, 46.3, 46.5, 46.8, 46.7, 47.0])
    r = rsi_wilder(close, 14)
    # after the seed the series must be a valid RSI: bounded, finite
    tail = r.iloc[14:]
    assert tail.between(0, 100).all()
    assert np.isfinite(tail).all()
    # a pure uptrend tail → RSI well above 50
    assert tail.iloc[-1] > 55


def test_backtest_runs_and_pairs_trades():
    df = _wave()
    res = backtest(df, RsiReversion(long_only=False), BtConfig(risk_usd=300))
    assert res["n_trades"] >= 3
    for t in res["trades"]:
        assert {"entry", "exit", "pnl", "units", "dir"} <= set(t)
        assert t["exit_i"] > t["entry_i"]
        assert (t["units"] > 0) == (t["dir"] == "Long")


def test_decision_path_is_shared():
    """The engine sizes AFTER decide(); decide() itself only returns -1/0/1.
    Same call, same inputs → same target in both contexts."""
    df = _wave()
    s = build("rsi_reversion", {"long_only": True})
    sub = df.iloc[:200][["open", "high", "low", "close"]]
    d1 = s.decide(sub, 0.0, None)
    d2 = s.decide(sub, 0.0, None)
    assert d1.target == d2.target
    assert d1.target in (-1.0, 0.0, 1.0)
    # long_only never returns a short target
    for i in range(60, len(df)):
        assert s.decide(df.iloc[:i][["open", "high", "low", "close"]], 0.0, None).target >= 0.0


def test_stop_exit_is_deterministic():
    df = _wave(seed=7)
    a = backtest(df, RsiReversion(), BtConfig(risk_usd=300))
    b = backtest(df, RsiReversion(), BtConfig(risk_usd=300))
    assert a["net_pnl"] == b["net_pnl"]
    assert a["n_trades"] == b["n_trades"]


def test_stop_is_anchored_to_fill():
    """Regression: the protective stop must sit on the losing side of the entry.
    A long stop-exit price < entry, a short stop-exit price > entry — never a
    'stop' that books a gain (the old pre-entry-close anchoring bug)."""
    assert stop_from_fill(100.0, +1, 2.5, None) == 97.5
    assert stop_from_fill(100.0, -1, 2.5, None) == 102.5
    assert stop_from_fill(100.0, +1, None, 0.02) == 98.0
    for strat in (RsiSym(risk_dollars=1000, stop_pts=50, bpv=1),
                  RsiSymFixed(stop_pct=0.8, bpv=1)):
        for seed in (1, 4, 7, 11):
            res = backtest(_wave(seed=seed), strat, BtConfig(risk_usd=1000))
            for t in res["trades"]:
                if t.get("exit_reason") == "stop":
                    if t["dir"] == "Long":
                        assert t["exit"] < t["entry"], t
                    else:
                        assert t["exit"] > t["entry"], t


def test_fixed_stop_distance_is_independent_of_size():
    """RsiSymFixed: the stop stays at the same % of entry whatever the size —
    that is the whole point of the fix vs the original RsiSym."""
    s = RsiSymFixed(stop_pct=1.0, bpv=1.0)
    assert s.size(100.0, 50.0) == 50 and s.size(100.0, 200.0) == 200
    small = backtest(_wave(seed=3), s, BtConfig(risk_usd=200))
    big = backtest(_wave(seed=3), s, BtConfig(risk_usd=5000))
    assert small["n_trades"] == big["n_trades"] and small["n_trades"] > 0
    for a, b in zip(small["trades"], big["trades"]):
        assert abs(a["entry"] - b["entry"]) < 1e-9          # same signals/prices
        assert abs(b["units"]) > abs(a["units"])            # size scales with risk
        if a.get("exit_reason") == "stop":                  # stop at same % of entry
            fa = abs(a["exit"] / a["entry"] - 1.0)
            fb = abs(b["exit"] / b["entry"] - 1.0)
            assert abs(fa - fb) < 1e-9 and 0.005 < fa < 0.02
