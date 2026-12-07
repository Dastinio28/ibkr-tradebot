"""Live loop. On every CLOSED bar: build the frame, ask the strategy for a target,
size it, and drive the account there via the idempotent broker. Never acts intrabar.
Round-turn trades are persisted for the Tradeframe journal."""
from __future__ import annotations
import sys
import time
import datetime as dt

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from core import Decision, stop_from_fill
from broker import Broker, Halt
from store import Store
from strategies import build


class Engine:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.sym = cfg["instrument"]["symbol"]
        self.strat = build(cfg["strategy"]["name"], cfg["strategy"]["params"])
        self.risk_usd = float(cfg["risk"]["risk_usd"])
        self.store = Store(cfg["paths"]["db"])
        self.broker = Broker(cfg)
        self._bars = None

    # ── lifecycle (used by run.py's supervisor and by run() alike) ──
    def start(self):
        self.broker.connect()
        b = self.cfg["bars"]
        self._bars = self.broker.ib.reqHistoricalData(
            self.broker.contract, endDateTime="", durationStr=_duration(b["size"]),
            barSizeSetting=b["size"], whatToShow=b["what"], useRTH=b.get("rth_only", True),
            formatDate=2, keepUpToDate=True)
        self.broker.ib.barUpdateEvent += self._on_bar
        self._reconcile()
        print(f"[{_now()}] engine up · {self.sym} · {b['size']} · mode={self.cfg['mode']}"
              f" · dry={getattr(self.broker, 'dry', False)}")

    def tick(self, seconds=3):
        self.broker.ib.sleep(seconds)
        if not self.broker.connected():
            raise ConnectionError("IBKR déconnecté")

    def run(self):
        self.start()
        while True:
            self.tick()

    # ── reconciliation after (re)start ──
    def _reconcile(self):
        pos = self.broker.position_units()
        ot = self.store.get("open_trade")
        if pos == 0 and ot:
            self.store.set("open_trade", None)
        if pos != 0 and not ot:
            self.store.set("open_trade", dict(
                entry_ts=int(time.time()), entry_px=self.broker.avg_cost() or self.broker._last_price(),
                qty=pos, dir="Long" if pos > 0 else "Short", strategy=self.strat.name))
        print(f"[{_now()}] reconcile · position IBKR={pos}")

    # ── per-bar ──
    def _on_bar(self, bars, has_new_bar):
        if not has_new_bar or len(bars) < self.strat.warmup + 2:
            return
        closed = bars[-2]                       # the bar that just finished
        df = pd.DataFrame(
            [(bar.open, bar.high, bar.low, bar.close) for bar in bars[:-1]],
            columns=["open", "high", "low", "close"])
        bar_epoch = closed.date.timestamp() if hasattr(closed.date, "timestamp") else time.time()
        self.store.bar(int(bar_epoch), self.sym, closed.open, closed.high, closed.low,
                       closed.close, getattr(closed, "volume", 0) or 0)

        # daily-loss kill-switch
        dp = self.broker.daily_pnl()
        if dp <= -self.broker.guard.max_daily_loss:
            self._flat_and_halt(f"perte journalière {dp:.0f}$")
            return
        if self.broker.guard.halted:
            return

        pos = self.broker.position_units()
        dec: Decision = self.strat.decide(df, _sign(pos), self._entry_px())
        self.store.decision(int(bar_epoch), self.sym, dec, pos)

        tsign = _sign(dec.target)
        if tsign == _sign(pos):                     # nothing to do (incl. hold)
            self._mark_equity()
            return

        try:
            # close first if flipping or exiting
            if pos != 0:
                exit_px = self.broker._last_price() or closed.close
                self.broker.set_position(0, None, None, bar_epoch, self.store)
                self._close_trade(exit_px, int(bar_epoch), dec.reason)
                print(f"[{_now()}] EXIT {self.sym} @~{exit_px} ({dec.reason})")
            # then open the new side if any
            if tsign != 0:
                units = int(self.strat.size(closed.close, self.risk_usd)) * tsign
                self.broker.set_position(units, dec.stop_dist, dec.stop_frac,
                                         bar_epoch, self.store)
                fill = self.broker.avg_cost() or closed.close
                stop_abs = stop_from_fill(fill, tsign, dec.stop_dist, dec.stop_frac)
                self.store.set("open_trade", dict(
                    entry_ts=int(bar_epoch), entry_px=fill, qty=units,
                    dir="Long" if units > 0 else "Short", strategy=self.strat.name))
                sa = f"{stop_abs:.2f}" if stop_abs else "n/a"
                print(f"[{_now()}] ENTER {units:+d} {self.sym} @~{fill:.2f} stop {sa}")
        except Halt as h:
            print(f"[{_now()}] ordre bloqué par garde-fou: {h}")
        self._mark_equity()

    # ── trade bookkeeping ──
    def _entry_px(self):
        ot = self.store.get("open_trade")
        return float(ot["entry_px"]) if ot else None

    def _close_trade(self, exit_px, exit_ts, reason):
        ot = self.store.get("open_trade")
        if not ot:
            return
        qty = int(ot["qty"])
        gross = (exit_px - float(ot["entry_px"])) * qty
        self.store.trade(symbol=self.sym, dir=ot["dir"], entry_ts=int(ot["entry_ts"]),
                         entry_px=float(ot["entry_px"]), qty=abs(qty), exit_ts=exit_ts,
                         exit_px=float(exit_px), pnl=round(gross, 2), commission=0.0,
                         reason=reason, strategy=ot.get("strategy", self.strat.name))
        self.store.set("open_trade", None)

    def _flat_and_halt(self, why):
        print(f"[{_now()}] KILL-SWITCH: {why} → flatten + halt")
        try:
            self.broker.flatten(why)
            if self.store.get("open_trade"):
                self._close_trade(self.broker._last_price(), int(time.time()), "kill_switch")
        finally:
            self.broker.guard.halted = True
            self.store.set("halt_reason", why)

    def _mark_equity(self):
        self.store.equity_point(int(time.time()), self.broker.net_liq())


def _sign(x):
    return 0.0 if x == 0 else (1.0 if x > 0 else -1.0)


def _now():
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _duration(bar_size: str) -> str:
    s = bar_size.lower()
    if "min" in s:
        return "5 D"
    if "hour" in s:
        return "40 D"
    return "2 Y"
