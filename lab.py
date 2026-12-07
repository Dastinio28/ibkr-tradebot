"""Backtest lab. Runs every registered strategy over a universe of free-data
instruments, each trade sized so the protective SL loses exactly RISK_USD ($10)
on the 1 000 $ IBKR account. Emits lab_results.json + lab_report.html.

The per-strategy 'explication' in the report is the strategy class docstring —
each strategy MUST document in its docstring the paper it is based on."""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path

from core import backtest, BtConfig
from strategies import REGISTRY
from data_free import load

ROOT = Path(__file__).parent
RISK_USD = 10.0
ACCOUNT_USD = 1000.0

# (label, yahoo symbol, interval, $ per 1.0 price move). ETF/stock/index/FX → 1.
# Daily only by default (Yahoo intraday/FX est lent et flaky) ; un agent peut
# ajouter des lignes intraday ou FX si un papier l'exige.
UNIVERSE = [
    ("Nasdaq-100 · QQQ · 1d", "QQQ", "1d", 1.0),
    ("S&P 500 · SPY · 1d", "SPY", "1d", 1.0),
    ("Gold · GLD · 1d", "GLD", "1d", 1.0),
    ("Treasuries 20y · TLT · 1d", "TLT", "1d", 1.0),
    ("Russell 2000 · IWM · 1d", "IWM", "1d", 1.0),
    ("MSCI EAFE · EFA · 1d", "EFA", "1d", 1.0),
]


def run(strategies: list[str] | None = None, universe=UNIVERSE) -> dict:
    names = strategies or list(REGISTRY)
    rows = []
    for sname in names:
        Strat = REGISTRY[sname]
        for label, sym, interval, bpv in universe:
            try:
                df = load(sym, interval)
                res = backtest(df, Strat(), BtConfig(fixed_risk_usd=RISK_USD, bpv=bpv,
                                                     start_equity=ACCOUNT_USD))
                rows.append(dict(
                    strategy=sname, market=label, n_trades=res["n_trades"],
                    net=round(res["net_pnl"], 2), pf=round(res["profit_factor"], 3),
                    wr=round(res["win_rate"] * 100, 1), rr=round(res["rr"], 2),
                    expectancy=round(res["expectancy"], 3),
                    maxdd=round(res["max_drawdown"], 2), avg_r=round(res["avg_r"], 3)))
            except Exception as e:  # noqa
                rows.append(dict(strategy=sname, market=label, error=str(e)[:200]))
    out = dict(generated=datetime.now(timezone.utc).isoformat(),
               risk_usd=RISK_USD, account_usd=ACCOUNT_USD, rows=rows)
    (ROOT / "lab_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (ROOT / "lab_report.html").write_text(_html(out), encoding="utf-8")
    return out


def _agg(rows, sname):
    r = [x for x in rows if x["strategy"] == sname and "error" not in x and x["n_trades"] >= 5]
    if not r:
        return None
    tot = sum(x["n_trades"] for x in r)
    return dict(
        markets=len(r), n_trades=tot,
        pf=round(sum(x["pf"] * x["n_trades"] for x in r if x["pf"] != float("inf")) / max(tot, 1), 2),
        wr=round(sum(x["wr"] * x["n_trades"] for x in r) / tot, 1),
        rr=round(sum(x["rr"] * x["n_trades"] for x in r if x["rr"] != float("inf")) / max(tot, 1), 2),
        net=round(sum(x["net"] for x in r), 2))


def _html(out) -> str:
    rows = out["rows"]
    blocks = []
    for sname, Strat in REGISTRY.items():
        doc = (Strat.__doc__ or "—").strip()
        a = _agg(rows, sname)
        head = (f"agrégé : PF {a['pf']} · WR {a['wr']} % · R:R {a['rr']} · "
                f"{a['n_trades']} trades sur {a['markets']} marchés · net {a['net']} $"
                if a else "aucun marché avec ≥ 5 trades")
        trs = "".join(
            (f"<tr><td>{x['market']}</td><td class=e>{x['error']}</td><td colspan=6></td></tr>"
             if "error" in x else
             f"<tr><td>{x['market']}</td><td>{x['n_trades']}</td><td>{x['pf']}</td>"
             f"<td>{x['wr']}</td><td>{x['rr']}</td><td>{x['expectancy']}</td>"
             f"<td>{x['maxdd']}</td><td>{x['avg_r']}</td></tr>")
            for x in rows if x["strategy"] == sname)
        blocks.append(f"""<section><h2>{sname}</h2><p class=doc>{doc}</p>
<p class=agg>{head}</p>
<table><tr><th>Marché<th>Trades<th>PF<th>WR %<th>R:R<th>Espér. $<th>MaxDD $<th>Moy. R</tr>{trs}</table></section>""")
    return f"""<!doctype html><meta charset=utf-8><title>Rapport backtest lab</title>
<style>body{{font:14px/1.55 -apple-system,Segoe UI,Roboto,sans-serif;background:#14140f;color:#eee;margin:0;padding:26px;max-width:960px;margin:auto}}
h1{{font-size:19px}} h2{{font-size:15px;margin:26px 0 6px;color:#fbbf24}}
.doc{{color:#bbb;white-space:pre-wrap;border-left:2px solid #333;padding-left:10px}}
.agg{{font-weight:700}} table{{border-collapse:collapse;width:100%;font-size:12px;margin-top:8px}}
td,th{{border:1px solid #333;padding:4px 8px;text-align:right}} td:first-child,th:first-child{{text-align:left}}
.e{{color:#f87171}}</style>
<h1>Rapport backtest lab — SL calibré à {out['risk_usd']:.0f} $ de risque sur {out['account_usd']:.0f} $</h1>
<p>Généré {out['generated']} · données Yahoo Finance · aucun ordre réel.</p>
{''.join(blocks)}"""
