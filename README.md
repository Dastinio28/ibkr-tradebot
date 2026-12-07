# ibkr-tradebot

A Python research and execution pipeline for systematic trading on Interactive Brokers: strategies are backtested with the same decision code that runs live, ranked with sample-size-aware verdicts, and executed through the TWS API behind layered risk guards. Closed trades are written to a Firestore trading journal.

## The problem

Retail trading bots often fail in two ways: the backtest and the live code drift apart, and backtest results are over-trusted. This project addresses both. One `Strategy.decide()` function is shared by the backtester and the live engine, parity tests check that they agree, and the lab reports which strategies failed as clearly as which ones passed.

## Key features

- **16 strategies** in a registry (`strategies.py`): RSI variants, Faber trend SMA, 12-1 momentum, Connors RSI(2), Donchian breakout, turn-of-month, low-volatility timing, 52-week high, and three BTC strategies. Ten have PowerLanguage twins in `strategies_pln/` for cross-checking in MultiCharts.
- **Backtest engine** (`core.py`): decisions on closed bars fill at the next bar's open, stops are checked intrabar on high/low, commission and slippage are modelled, and a lab mode fixes the dollar risk per trade.
- **Strategy lab** (`lab.py`, `make_lab_report.py`): runs every strategy across a basket of markets, writes `lab_results.json` and an HTML report with verdicts and an equity-curve correlation table.
- **Live execution** (`engine.py`, `broker.py`) with `ib_async`: orders are idempotent (only the delta to the target position is sent), a real `STP GTC` stop is placed at the broker on every entry, and a dry-run mode logs orders without sending them.
- **Risk guards** (`RiskGuard` in `broker.py`): maximum position size, daily loss limit with a kill switch that flattens all positions, orders per hour, stale-bar detection and trading hours.
- **State and journal**: SQLite state written before and after each order (`store.py`); closed trades pushed to Firestore over REST with a service account (`journal.py`).

## Architecture

```
run.py            CLI: test | backtest | lab | live [--dry] | journal
strategies.py     Strategy classes + REGISTRY (decide() shared by backtest and live)
core.py           indicators, backtester, metrics, HTML report
lab.py            multi-market lab → lab_results.json + report
data_free.py      Yahoo Finance loader with a parquet cache
engine.py         live loop on closed bars, reconnection
broker.py         IBKR adapter (ib_async), delta orders, broker-side stops, RiskGuard
store.py          SQLite state and equity points
journal.py        Firestore REST writer for closed trades
```

## Results, honestly reported

The lab run of 2026-09-04 tested 10 strategies on 6 ETFs with about 15 years of daily bars and a fixed risk per trade.

| Verdict | Strategies (aggregate profit factor, trades) |
|---|---|
| Keep | low_vol_timing (2.06, 233), rsi2_connors (1.78, 608), trend_sma (1.41, 665), rsi_sym (1.31, 254) |
| Needs rework | momentum_12_1 (1.28), turn_of_month (1.13), fifty_two_week_high (downgraded: high PF from only 5–8 trades per market) |
| Rejected | rsi_reversion (0.94), donchian_breakout (0.92) |

Caveats: the aggregate profit factor is a trade-weighted average of per-market values, not a pooled figure, and markets with an infinite PF are excluded. An edge found on S&P 500 futures in MultiCharts did not transfer to ETFs on 4-hour bars (PF 0.79). The BTC strategies are not yet included in the lab results. None of this is investment advice.

## Tech stack

Python 3, ib_async 1.0.3, pandas, NumPy, PyYAML, yfinance, pyarrow, google-auth, requests, pytest. PowerLanguage (MultiCharts) for strategy twins.

## Getting started

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_venv.ps1   # creates a virtual environment
python run.py test                 # parity and sanity tests (offline)
python run.py lab                  # multi-market lab from free daily data
python run.py backtest --csv bars.csv
python run.py live --dry           # live loop without sending orders
```

Copy a `config*.yaml`, set your own IBKR account ID and, for the journal, the path to a Firebase service-account key. Use a paper-trading port (7497 for TWS, 4002 for Gateway) unless you intend to trade real money.

### Tests

10 tests in `tests/` cover RSI correctness, the shared decision path between backtest and live, the absence of look-ahead and stop anchoring. Last recorded run: 10/10 passing (2026-09-04).

```powershell
python -m pytest tests
```

## Status

Research and paper trading only; no live trading has been run. Known gaps: `mode: paper` in the configuration does not by itself block a live TWS port (it only prints a warning), BTC strategies are not in the lab results yet, and there is no CI.

## Future work

- Make paper mode refuse live ports outright.
- Walk-forward and out-of-sample validation in the lab.
- Add the BTC strategies to the lab and report.
- CI running the parity tests.

## Disclaimer

Educational and research software. Trading involves substantial risk of loss.

## License

No license has been granted: all rights reserved.
