"""Shared math. The SAME indicator code and the SAME Strategy.decide() run in
backtest and in live — that is the main defence against logic drift / bugs."""
from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np
import pandas as pd


# ─────────────────────────── indicators ───────────────────────────
def rsi_wilder(close: pd.Series, length: int) -> pd.Series:
    """Wilder RSI, vectorised (EWM alpha=1/length, adjust=False = Wilder smoothing).
    Converges to the MultiCharts / EasyLanguage RSI within ~2·length bars; strategies
    only read it after their warmup, so the tiny seed difference is irrelevant.
    Vectorised because decide() recomputes it on every bar — the old Python loop was
    O(n²) and made real-data backtests unusably slow."""
    s = pd.Series(np.asarray(close, dtype=float))
    delta = s.diff()
    up = delta.clip(lower=0.0)
    dn = (-delta).clip(lower=0.0)
    au = up.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    ad = dn.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    rs = au / ad.replace(0.0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    out = out.where(ad != 0, 100.0)             # only gains in the window → RSI 100
    return out.fillna(50.0).reset_index(drop=True)


def atr_wilder(df: pd.DataFrame, length: int) -> pd.Series:
    h, l, c = df["high"].astype(float), df["low"].astype(float), df["close"].astype(float)
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


# ─────────────────────────── strategy base ───────────────────────────
@dataclass
class Decision:
    target: float                       # desired signed exposure: -1 / 0 / +1
    stop_dist: float | None = None      # protective-stop distance, in PRICE units, from the fill
    stop_frac: float | None = None      # ... or as a fraction of the fill price
    reason: str = ""


def stop_from_fill(fill: float, side: int, dist: float | None, frac: float | None):
    """Anchor the protective stop to the ACTUAL fill price (not a pre-entry close),
    so a long stop is always <= fill and a short stop always >= fill."""
    if fill <= 0 or side == 0:
        return None
    if dist is not None:
        return fill - side * abs(dist)
    if frac is not None:
        return fill * (1.0 - side * abs(frac))
    return None


class Strategy:
    name = "base"
    warmup = 50
    p: dict = {}

    def decide(self, df: pd.DataFrame, pos_sign: float, entry: float | None) -> Decision:
        """df ends at the just-closed bar (cols: open/high/low/close). pos_sign is
        -1/0/+1, entry is the fill price of the open position (or None)."""
        raise NotImplementedError

    def size(self, price: float, risk_usd: float) -> int:
        """Absolute unit count for a fresh entry. Default = risk-based on stop_pct.
        Same call is used by backtest and live."""
        per = price * float(self.p.get("stop_pct", 2.0)) / 100.0
        return max(1, int(risk_usd // per)) if per > 0 else 1


# ─────────────────────────── backtester ───────────────────────────
@dataclass
class BtConfig:
    risk_usd: float = 300.0
    start_equity: float = 100_000.0
    commission_per_unit: float = 0.005
    slippage_bps: float = 1.0
    fixed_risk_usd: float | None = None   # lab mode: 1 unit, SL placed so the SL loss == this
    bpv: float = 1.0                      # point value ($ per 1.0 price move per unit)


def backtest(df: pd.DataFrame, strat: Strategy, cfg: BtConfig | None = None) -> dict:
    """Bar-loop. A decision taken on bar i is executed at the OPEN of bar i+1
    ('next bar at market', identical to the PowerLanguage version). The protective
    stop is checked intrabar against low/high."""
    cfg = cfg or BtConfig()
    d = df.reset_index(drop=True)
    for col in ("open", "high", "low", "close"):
        d[col] = d[col].astype(float)
    n = len(d)

    pos = 0
    entry = 0.0
    cur_stop: float | None = None          # protective stop of the OPEN position
    cash = cfg.start_equity
    eq = np.full(n, cfg.start_equity)
    pending: Decision | None = None
    cur: dict | None = None
    closed: list[dict] = []

    def _tsig(x):
        return 0 if x == 0 else (1 if x > 0 else -1)

    def do_close(i, px, reason):
        nonlocal pos, entry, cash, cur, cur_stop
        pnl = (px - entry) * pos * cfg.bpv - abs(pos) * cfg.commission_per_unit
        cash += pnl
        cur.update(exit_i=i, exit_time=str(d.at[i, "time"]) if "time" in d else i,
                   exit=px, pnl=pnl, exit_reason=reason)
        closed.append(cur)
        pos, entry, cur, cur_stop = 0, 0.0, None, None

    def do_open(i, o, tsign, dec):
        nonlocal pos, entry, cash, cur, cur_stop
        if cfg.fixed_risk_usd:
            units = tsign                                  # 1 unit
            px = o * (1 + tsign * cfg.slippage_bps / 1e4)
            cur_stop = px - tsign * (cfg.fixed_risk_usd / cfg.bpv)   # SL loss == fixed_risk_usd
        else:
            units = int(strat.size(o, cfg.risk_usd)) * tsign
            px = o * (1 + np.sign(units) * cfg.slippage_bps / 1e4)
            cur_stop = stop_from_fill(px, tsign, dec.stop_dist, dec.stop_frac)
        cash -= abs(units) * cfg.commission_per_unit
        pos, entry = units, px
        cur = dict(entry_i=i, entry_time=str(d.at[i, "time"]) if "time" in d else i,
                   entry=px, units=units, dir="Long" if units > 0 else "Short")

    for i in range(n):
        o, hi, lo, c = (d.at[i, "open"], d.at[i, "high"], d.at[i, "low"], d.at[i, "close"])

        # 1. execute the order decided on the previous bar (flat/flip/exit)
        if pending is not None:
            tsign = _tsig(pending.target)
            if pos != 0 and tsign != np.sign(pos):
                do_close(i, o * (1 - np.sign(pos) * cfg.slippage_bps / 1e4), "signal")
            if tsign != 0 and pos == 0:
                do_open(i, o, tsign, pending)
            pending = None

        # 2. protective stop, intrabar (uses the stop carried by the entry Decision)
        if pos != 0 and cur_stop:
            if (pos > 0 and lo <= cur_stop) or (pos < 0 and hi >= cur_stop):
                do_close(i, cur_stop, "stop")

        # 3. decision on the just-closed bar — act whenever desired sign != current
        if strat.warmup <= i < n - 1:
            cols = ["open", "high", "low", "close"] + (["time"] if "time" in d.columns else [])
            sub = d.iloc[: i + 1][cols]
            dec = strat.decide(sub, float(np.sign(pos)), entry or None)
            if _tsig(dec.target) != np.sign(pos):
                pending = dec

        eq[i] = cash + (pos * (c - entry) * cfg.bpv if pos else 0.0)

    return _metrics(d, closed, eq, cfg)


def _metrics(d, closed, eq, cfg) -> dict:
    pnls = np.array([t["pnl"] for t in closed], dtype=float)
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]
    gross_p = float(wins.sum())
    gross_l = float(-losses.sum())
    peak = np.maximum.accumulate(eq)
    dd = eq - peak
    ret = eq[-1] / cfg.start_equity - 1.0
    unit_risk = cfg.fixed_risk_usd or cfg.risk_usd
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(-losses.mean()) if len(losses) else 0.0
    return dict(
        trades=closed,
        n_trades=len(closed),
        net_pnl=float(pnls.sum()),
        gross_profit=gross_p,
        gross_loss=gross_l,
        profit_factor=(gross_p / gross_l) if gross_l > 0 else float("inf"),
        win_rate=float(len(wins) / len(pnls)) if len(pnls) else 0.0,
        avg_win=avg_win,
        avg_loss=avg_loss,
        rr=(avg_win / avg_loss) if avg_loss > 0 else float("inf"),
        avg_r=float(pnls.mean() / unit_risk) if len(pnls) and unit_risk else 0.0,
        expectancy=float(pnls.mean()) if len(pnls) else 0.0,
        max_drawdown=float(dd.min()),
        max_drawdown_pct=float((dd / peak).min() * 100.0),
        total_return_pct=float(ret * 100.0),
        equity=eq.tolist(),
        start_equity=cfg.start_equity,
    )


# ─────────────────────────── html report ───────────────────────────
def report_html(res: dict, title: str) -> str:
    eq = res["equity"]
    if eq:
        lo, hi = min(eq), max(eq)
        rng = (hi - lo) or 1.0
        pts = " ".join(f"{i/(len(eq)-1)*760:.1f},{170-(v-lo)/rng*150:.1f}"
                       for i, v in enumerate(eq)) if len(eq) > 1 else ""
    else:
        pts = ""
    rows = "".join(
        f"<tr><td>{t.get('dir','')}</td><td>{t.get('entry_time','')}</td>"
        f"<td>{t['entry']:.2f}</td><td>{t.get('exit_time','')}</td><td>{t['exit']:.2f}</td>"
        f"<td>{t.get('units','')}</td><td class='{'p' if t['pnl']>=0 else 'n'}'>{t['pnl']:.2f}</td>"
        f"<td>{t.get('exit_reason','')}</td></tr>"
        for t in res["trades"][-400:])
    kv = [
        ("Trades", res["n_trades"]),
        ("Net P&amp;L", f"{res['net_pnl']:.2f}"),
        ("Profit factor", f"{res['profit_factor']:.2f}"),
        ("Win rate", f"{res['win_rate']*100:.1f} %"),
        ("Avg R / trade", f"{res['avg_r']:.2f}"),
        ("Expectancy", f"{res['expectancy']:.2f}"),
        ("Max drawdown", f"{res['max_drawdown']:.2f} ({res['max_drawdown_pct']:.1f} %)"),
        ("Total return", f"{res['total_return_pct']:.1f} %"),
    ]
    cards = "".join(f"<div class=c><b>{v}</b><span>{k}</span></div>" for k, v in kv)
    return f"""<!doctype html><meta charset=utf-8><title>{title}</title>
<style>body{{font:14px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;background:#14140f;color:#eee;margin:0;padding:24px}}
h1{{font-size:18px}}.grid{{display:flex;flex-wrap:wrap;gap:10px;margin:16px 0}}
.c{{background:#20201c;border:1px solid #333;border-radius:10px;padding:12px 16px;min-width:130px}}
.c b{{display:block;font-size:17px}}.c span{{color:#999;font-size:11px}}
table{{border-collapse:collapse;width:100%;font-size:12px;margin-top:12px}}
td,th{{border:1px solid #333;padding:4px 8px;text-align:right}}.p{{color:#10b981}}.n{{color:#f87171}}
svg{{background:#20201c;border:1px solid #333;border-radius:10px}}</style>
<h1>{title}</h1><div class=grid>{cards}</div>
<svg viewBox="0 0 760 180" width="100%" height="200"><polyline fill=none stroke=#3b82f6 stroke-width=1.5 points="{pts}"/></svg>
<table><tr><th>Dir<th>Entrée<th>Px<th>Sortie<th>Px<th>Qté<th>P&amp;L<th>Raison</tr>{rows}</table>"""
