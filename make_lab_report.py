"""Génère le rapport comparatif final (écran + impression) à partir de
lab_results.json + les docstrings de strategies.REGISTRY. Corrélation des
equity curves recalculée sur un instrument commun (QQQ 1d) pour que les
séries soient alignées sur les mêmes dates.

Usage: PY make_lab_report.py "chemin/de/sortie.html"
"""
from __future__ import annotations
import json
import sys

try:                                    # Microsoft-Store Python console = cp1252
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from core import backtest, BtConfig
from strategies import REGISTRY
from data_free import load
import lab

ROOT = Path(__file__).parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "Rapport backtest lab.html"

results = json.loads((ROOT / "lab_results.json").read_text(encoding="utf-8"))
rows = results["rows"]
RISK_USD = results["risk_usd"]
ACCOUNT_USD = results["account_usd"]

VERDICT_ORDER = {"gardable": 0, "à retravailler": 1, "à jeter": 2}


def verdict(agg, sname):
    if not agg:
        return "à jeter", "aucun marché avec ≥ 5 trades"
    per_market = [r["n_trades"] for r in rows if r["strategy"] == sname and "error" not in r]
    thin = not per_market or max(per_market) < 15
    if agg["pf"] > 1.3 and agg["n_trades"] >= 20 and not thin:
        return "gardable", f"PF {agg['pf']} > 1.3 et {agg['n_trades']} trades ≥ 20"
    if agg["pf"] > 1.3 and thin:
        return ("à retravailler",
                f"PF {agg['pf']} élevé mais aucun marché individuel n'atteint 15 trades — "
                f"échantillon trop mince par instrument, PF dominé par 1-2 trades extrêmes")
    if agg["pf"] >= 1.0:
        return "à retravailler", f"PF {agg['pf']} proche de l'équilibre ({agg['n_trades']} trades)"
    return "à jeter", f"PF {agg['pf']} < 1 sur {agg['n_trades']} trades"


def best_row(sname):
    cand = [r for r in rows if r["strategy"] == sname and "error" not in r and r["n_trades"] >= 5]
    if not cand:
        cand = [r for r in rows if r["strategy"] == sname and "error" not in r]
    if not cand:
        return None
    return max(cand, key=lambda r: (r["pf"] if r["pf"] != float("inf") else 1e9))


# ── corrélation : recalcul de chaque stratégie sur QQQ 1d (même dates) ──
qqq = load("QQQ", "1d")
curves = {}
for sname, Strat in REGISTRY.items():
    try:
        res = backtest(qqq, Strat(), BtConfig(fixed_risk_usd=RISK_USD, bpv=1.0, start_equity=ACCOUNT_USD))
        curves[sname] = np.asarray(res["equity"], dtype=float)
    except Exception:
        pass

names = list(curves)
rets = {n: np.diff(curves[n]) for n in names}  # $ P&L journalier, pas besoin de %
minlen = min(len(r) for r in rets.values()) if rets else 0
mat = np.array([rets[n][-minlen:] for n in names]) if minlen else np.zeros((0, 0))
corr = np.corrcoef(mat) if mat.size and mat.shape[0] > 1 else None


def avg_abs_corr(sname):
    if corr is None or sname not in names or len(names) < 2:
        return None
    i = names.index(sname)
    others = [abs(corr[i, j]) for j in range(len(names)) if j != i]
    return sum(others) / len(others) if others else None


# ── blocs par stratégie ──
blocks = []
head_rows = []
for sname, Strat in REGISTRY.items():
    doc = (Strat.__doc__ or "—").strip()
    agg = lab._agg(rows, sname)
    b = best_row(sname)
    v, vreason = verdict(agg, sname)
    ac = avg_abs_corr(sname)

    if agg:
        agg_html = (f"<b>Agrégé (marchés ≥ 5 trades)</b> : PF {agg['pf']} · WR {agg['wr']} % · "
                    f"R:R {agg['rr']} · {agg['n_trades']} trades sur {agg['markets']} marché(s) · "
                    f"net {agg['net']:+.0f} $")
    else:
        agg_html = "<b>Agrégé</b> : aucun marché avec ≥ 5 trades — échantillon trop faible."

    if b and "error" not in b:
        best_html = (f"<b>Meilleur instrument</b> ({b['market']}) : PF {b['pf']} · WR {b['wr']} % · "
                     f"R:R {b['rr']} · espérance {b['expectancy']:+.2f} $/trade · "
                     f"maxDD {b['maxdd']:.0f} $ · {b['n_trades']} trades · moy. {b['avg_r']:+.2f} R")
    else:
        best_html = "<b>Meilleur instrument</b> : —"

    trs = "".join(
        (f"<tr><td>{x['market']}</td><td class=e colspan=7>{x['error']}</td></tr>"
         if "error" in x else
         f"<tr><td>{x['market']}</td><td>{x['n_trades']}</td><td>{x['pf']}</td>"
         f"<td>{x['wr']}</td><td>{x['rr']}</td><td>{x['expectancy']:+.2f}</td>"
         f"<td>{x['maxdd']:.0f}</td><td>{x['avg_r']:+.2f}</td></tr>")
        for x in rows if x["strategy"] == sname)

    vclass = {"gardable": "v-ok", "à retravailler": "v-mid", "à jeter": "v-bad"}[v]
    blocks.append(f"""<section class=strat id="s-{sname}">
<h2>{sname} <span class="pill {vclass}">{v}</span></h2>
<p class=doc>{doc}</p>
<p class=metrics>{agg_html}<br>{best_html}</p>
<p class=verdict>Verdict : <b class="{vclass}">{v}</b> — {vreason}</p>
<div class=tblwrap><table class=detail><thead><tr><th>Marché<th>Trades<th>PF<th>WR %<th>R:R<th>Espér. $<th>MaxDD $<th>Moy. R</thead>
<tbody>{trs}</tbody></table></div>
</section>""")

    head_rows.append(dict(name=sname, verdict=v, agg=agg, best=b,
                           corr=ac, order=VERDICT_ORDER[v]))

head_rows.sort(key=lambda r: (r["order"], -(r["agg"]["pf"] if r["agg"] else -9)))

_VCLASS = {"gardable": "v-ok", "à retravailler": "v-mid", "à jeter": "v-bad"}


def _head_row(r):
    a = r["agg"]
    corr_cell = f"{r['corr']:.2f}" if r["corr"] is not None else "—"
    return (f"<tr><td><a href='#s-{r['name']}'>{r['name']}</a></td>"
            f"<td>{a['pf'] if a else '—'}</td>"
            f"<td>{a['wr'] if a else '—'}</td>"
            f"<td>{a['rr'] if a else '—'}</td>"
            f"<td>{a['n_trades'] if a else 0}</td>"
            f"<td>{corr_cell}</td>"
            f"<td class='{_VCLASS[r['verdict']]}'>{r['verdict']}</td></tr>")


head_trs = "".join(_head_row(r) for r in head_rows)

# corrélation complète
corr_table = ""
if corr is not None:
    hdr = "".join(f"<th>{n}" for n in names)
    body = ""
    for i, n in enumerate(names):
        cells = "".join(f"<td class='{'hi' if i!=j and abs(corr[i,j])>0.5 else ''}'>{corr[i,j]:+.2f}</td>"
                        for j in range(len(names)))
        body += f"<tr><td>{n}</td>{cells}</tr>"
    corr_table = f"""<h2>Corrélation des equity curves (rendements $ journaliers, recalculés sur QQQ 1d)</h2>
<div class=tblwrap><table class=corr><thead><tr><th>{hdr}</thead><tbody>{body}</tbody></table></div>
<p class=note>Cellules en gras/rouge : |corrélation| &gt; 0.5 — diversification faible entre ces deux stratégies.</p>"""

html = f"""<!doctype html><html><head><meta charset=utf-8><title>Rapport backtest lab</title>
<style>
:root{{color-scheme:dark}}
body{{font:14px/1.55 -apple-system,Segoe UI,Roboto,sans-serif;background:#14140f;color:#eee;margin:0;padding:28px;max-width:980px;margin:auto}}
h1{{font-size:20px;margin-bottom:4px}} h2{{font-size:16px;margin:28px 0 6px;color:#fbbf24}}
.intro{{color:#aaa;font-size:12.5px;border-left:2px solid #333;padding-left:10px;margin:10px 0 20px}}
.doc{{color:#ccc;white-space:pre-wrap;border-left:2px solid #333;padding-left:10px;font-size:13px}}
.metrics{{margin:8px 0}} .verdict{{margin:4px 0 10px}}
.pill{{font-size:11px;padding:2px 8px;border-radius:10px;margin-left:8px}}
.v-ok{{background:#064e3b;color:#6ee7b7}} .v-mid{{background:#3f3a12;color:#fbbf24}} .v-bad{{background:#4c1414;color:#f87171}}
table{{border-collapse:collapse;width:100%;font-size:12px}}
td,th{{border:1px solid #333;padding:4px 8px;text-align:right}} td:first-child,th:first-child{{text-align:left}}
.e{{color:#f87171;text-align:left}} .tblwrap{{overflow-x:auto}}
table.corr td.hi{{color:#f87171;font-weight:700}}
.note{{color:#999;font-size:11.5px}}
a{{color:#93c5fd}}
@media print {{
  @page {{ size: A4; margin: 14mm 12mm; }}
  body{{background:#fff;color:#111;max-width:none;padding:0}}
  .doc,.intro{{border-left-color:#999;color:#333}}
  h1,h2,h3{{break-after:avoid;color:#111}}
  section.strat{{break-inside:avoid}}
  p,li{{orphans:3;widows:3}}
  .tblwrap{{overflow-x:visible}}
  table{{table-layout:fixed;width:100%;min-width:0}}
  thead{{display:table-header-group}}
  th,td{{font-size:9px;padding:4px 5px;white-space:normal;overflow-wrap:break-word;word-break:break-word;border-color:#999}}
  tr{{break-inside:avoid}}
  table.detail th:nth-child(1),table.detail td:nth-child(1){{width:22%}}
  .pill{{white-space:normal}}
  a{{color:#111;text-decoration:none}}
}}
</style></head><body>
<h1>Rapport backtest lab — SL calibré à {RISK_USD:.0f} $ de risque fixe sur un compte de {ACCOUNT_USD:.0f} $</h1>
<p class=intro>Généré {datetime.now(timezone.utc).isoformat()} · données quotidiennes Yahoo Finance
(QQQ/SPY/GLD/TLT/IWM/EFA, ~15 ans) · <b>aucun ordre réel envoyé, aucun appel de trading</b> —
backtest seul. Ceci n'est pas un conseil d'investissement. Chaque stratégie backtestée avec
1 unité et un stop protecteur placé pour perdre exactement {RISK_USD:.0f} $ si touché.</p>

<h2>Tableau de tête — trié par verdict puis par Profit Factor agrégé</h2>
<div class=tblwrap><table><thead><tr><th>Stratégie<th>PF<th>WR %<th>R:R<th>Trades<th>Corr. moy. |·|<th>Verdict</thead>
<tbody>{head_trs}</tbody></table></div>

{corr_table}

{''.join(blocks)}
</body></html>"""

OUT.write_text(html, encoding="utf-8")
print(f"rapport → {OUT} ({len(html)} caractères)")
