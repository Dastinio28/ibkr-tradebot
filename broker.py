"""IBKR access (ib_async) + hard risk guards. Order logic is idempotent: it drives
the account TOWARD a desired signed position and only ever sends the delta, so a
crash-restart reconciles instead of double-filling. Every entry carries a real STP
resting at IBKR, so a dead bot still has protection."""
from __future__ import annotations
import datetime as dt
import time

from ib_async import IB, Stock, Future, CFD, MarketOrder, StopOrder, util

util.logToConsole("WARNING")


def make_contract(ins: dict):
    t = ins["sec_type"].upper()
    if t == "STK":
        return Stock(ins["symbol"], ins.get("exchange", "SMART"), ins.get("currency", "USD"))
    if t == "CFD":
        return CFD(ins["symbol"], ins.get("exchange", "SMART"), ins.get("currency", "USD"))
    if t == "FUT":
        return Future(ins["symbol"], ins["last_trade"], ins.get("exchange", "GLOBEX"),
                      currency=ins.get("currency", "USD"), multiplier=str(ins.get("multiplier", "")))
    raise ValueError(f"sec_type non géré: {t}")


class Halt(Exception):
    """Trading disabled for the session (daily loss hit, or manual)."""


class RiskGuard:
    def __init__(self, r: dict):
        self.max_pos_usd = float(r["max_position_usd"])
        self.max_daily_loss = float(r["max_daily_loss_usd"])
        self.max_orders_h = int(r["max_orders_per_hour"])
        self.stale_s = int(r["stale_bar_seconds"])
        w = r.get("trading_window") or ["00:00", "23:59"]
        self.win = (dt.time.fromisoformat(w[0]), dt.time.fromisoformat(w[1]))
        self._order_times: list[float] = []
        self.halted = False

    def in_window(self, now: dt.datetime | None = None) -> bool:
        t = (now or dt.datetime.now()).time()
        return self.win[0] <= t <= self.win[1]

    def bar_fresh(self, bar_epoch: float) -> bool:
        return (time.time() - bar_epoch) <= self.stale_s

    def check_new_entry(self, price: float, units: int, bar_epoch: float):
        if self.halted:
            raise Halt("session halted")
        if not self.in_window():
            raise Halt("hors fenêtre de trading")
        if not self.bar_fresh(bar_epoch):
            raise Halt("données périmées")
        if abs(units) * price > self.max_pos_usd:
            raise Halt(f"taille {abs(units)*price:.0f}$ > plafond {self.max_pos_usd:.0f}$")
        self._rate()

    def _rate(self):
        now = time.time()
        self._order_times = [t for t in self._order_times if now - t < 3600]
        if len(self._order_times) >= self.max_orders_h:
            raise Halt("débit d'ordres/heure atteint")
        self._order_times.append(now)


class Broker:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.ib = IB()
        self.ins = cfg["instrument"]
        self.contract = make_contract(self.ins)
        self.account = cfg["ib"]["account"]
        self.guard = RiskGuard(cfg["risk"])
        self._pnl = None
        self.dry = False          # True → log intended orders, send nothing

    # ── connection ──
    def connect(self):
        c = self.cfg["ib"]
        self.ib.connect(c["host"], int(c["port"]), clientId=int(c["client_id"]), timeout=15)
        self.ib.qualifyContracts(self.contract)
        self._pnl = self.ib.reqPnL(self.account)
        self.ib.sleep(1.0)

    def connected(self) -> bool:
        return self.ib.isConnected()

    def disconnect(self):
        try:
            self.ib.disconnect()
        except Exception:
            pass

    # ── account state ──
    def position_units(self) -> int:
        for p in self.ib.positions(self.account):
            if p.contract.conId == self.contract.conId:
                return int(p.position)
        return 0

    def avg_cost(self) -> float:
        for p in self.ib.positions(self.account):
            if p.contract.conId == self.contract.conId and p.position:
                mult = float(getattr(self.contract, "multiplier", "") or 1)
                return p.avgCost / (mult or 1)
        return 0.0

    def daily_pnl(self) -> float:
        self.ib.sleep(0)
        if self._pnl and self._pnl.dailyPnL == self._pnl.dailyPnL:  # not NaN
            return float(self._pnl.dailyPnL)
        return 0.0

    def net_liq(self) -> float:
        for v in self.ib.accountValues(self.account):
            if v.tag == "NetLiquidation":
                return float(v.value)
        return 0.0

    # ── orders ──
    def _open_stops(self):
        out = []
        for tr in self.ib.openTrades():
            if tr.contract.conId == self.contract.conId and tr.order.orderType in ("STP", "STP LMT"):
                out.append(tr)
        return out

    def cancel_stops(self):
        if self.dry:
            return
        for tr in self._open_stops():
            self.ib.cancelOrder(tr.order)
        self.ib.sleep(0.5)

    def flatten(self, reason="flatten"):
        self.cancel_stops()
        u = self.position_units()
        if u and not self.dry:
            o = MarketOrder("SELL" if u > 0 else "BUY", abs(u))
            o.account = self.account
            self.ib.placeOrder(self.contract, o)
            self._await_fill(o)
        elif u:
            print(f"[DRY] flatten {u:+d} {self.ins['symbol']}")
        return u

    def set_position(self, desired: int, stop_dist: float | None, stop_frac: float | None,
                     bar_epoch: float, store=None):
        """Move the account to `desired` signed units (delta only). The protective
        STP is computed from the ACTUAL fill price, not from a pre-entry quote."""
        from core import stop_from_fill
        cur = self.position_units()
        entering = desired != 0 and cur == 0
        px = self._last_price()

        if entering:
            self.guard.check_new_entry(px, desired, bar_epoch)  # raises Halt

        self.cancel_stops()
        delta = desired - cur
        if delta != 0:
            action = "BUY" if delta > 0 else "SELL"
            if store:
                store.order(ts=int(time.time()), symbol=self.ins["symbol"], kind="MKT",
                            side=action, qty=abs(delta), status="dry" if self.dry else "sent")
            if self.dry:
                print(f"[DRY] {action} {abs(delta)} {self.ins['symbol']} (cur={cur} → {desired})")
            else:
                o = MarketOrder(action, abs(delta)); o.account = self.account
                tr = self.ib.placeOrder(self.contract, o)
                self._await_fill(o)
                if store:
                    for f in tr.fills:
                        store.fill(int(f.time.timestamp()), self.ins["symbol"], f.execution.side,
                                   int(f.execution.shares), float(f.execution.price),
                                   float(getattr(f.commissionReport, "commission", 0.0) or 0.0),
                                   f.execution.execId)

        stop_price = None
        if desired != 0 and (stop_dist is not None or stop_frac is not None):
            fill = self.avg_cost() or px
            stop_price = stop_from_fill(fill, 1 if desired > 0 else -1, stop_dist, stop_frac)
        if desired != 0 and stop_price:
            action = "SELL" if desired > 0 else "BUY"
            if store:
                store.order(ts=int(time.time()), symbol=self.ins["symbol"], kind="STP",
                            side=action, qty=abs(desired), stop_price=float(stop_price),
                            status="dry" if self.dry else "resting")
            if self.dry:
                print(f"[DRY] STP {action} {abs(desired)} {self.ins['symbol']} @ {stop_price:.2f}")
            else:
                s = StopOrder(action, abs(desired), round(float(stop_price), 4))
                s.account = self.account; s.tif = "GTC"
                self.ib.placeOrder(self.contract, s)
        self.ib.sleep(0.5)

    # ── helpers ──
    def _await_fill(self, order, timeout=30) -> bool:
        end = time.time() + timeout
        while time.time() < end:
            self.ib.sleep(0.25)
            for t in self.ib.trades():
                if t.order.orderId == order.orderId:
                    st = t.orderStatus.status
                    if st == "Filled":
                        return True
                    if st in ("Cancelled", "ApiCancelled", "Inactive"):
                        raise Halt(f"ordre rejeté/annulé: {st}")
        raise Halt("timeout d'exécution — position peut-être partielle, vérifier TWS")

    def _last_price(self) -> float:
        t = self.ib.reqMktData(self.contract, "", True, False)
        self.ib.sleep(1.2)
        for cand in (t.last, t.close, t.marketPrice()):
            if cand and cand == cand and cand > 0:
                self.ib.cancelMktData(self.contract)
                return float(cand)
        self.ib.cancelMktData(self.contract)
        return 0.0
