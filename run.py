"""CLI + supervisor.

  python run.py backtest [--csv bars.csv] [--report out.html]
  python run.py test
  python run.py journal [--once]
  python run.py live [--dry]

live is PAPER unless config mode=live AND a file  I_UNDERSTAND_LIVE.txt  sits next
to this script. The supervisor reconnects with backoff and fires the Tradeframe
sync at the configured times (2×/day)."""
from __future__ import annotations
import sys
import time
import datetime as dt
from pathlib import Path

try:                                    # Microsoft-Store Python console = cp1252
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import yaml
import pandas as pd

ROOT = Path(__file__).parent
CONFIRM = ROOT / "I_UNDERSTAND_LIVE.txt"


def load_cfg(path: str | None = None) -> dict:
    p = Path(path) if path else (ROOT / "config.yaml")
    if not p.is_absolute():
        p = ROOT / p
    with open(p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    tag = p.stem                                   # per-config sqlite so parallel bots don't clash
    for k in ("db", "reports", "logs"):
        base = cfg["paths"][k]
        if k == "db" and tag != "config":
            base = base.replace(".db", f".{tag}.db")
        cfg["paths"][k] = str(ROOT / base)
    cfg["_tag"] = tag
    return cfg


# ─────────────── backtest ───────────────
def cmd_backtest(args):
    from core import backtest, BtConfig, report_html
    from strategies import build
    cfg = load_cfg(_opt(args, "--config"))
    csv = _opt(args, "--csv")
    if csv:
        df = pd.read_csv(csv)
        df.columns = [c.lower() for c in df.columns]
    else:
        df = _fetch_bars(cfg)
    strat = build(cfg["strategy"]["name"], cfg["strategy"]["params"])
    res = backtest(df, strat, BtConfig(risk_usd=cfg["risk"]["risk_usd"]))
    outdir = Path(cfg["paths"]["reports"]); outdir.mkdir(parents=True, exist_ok=True)
    out = _opt(args, "--report") or str(outdir / f"{strat.name}_{cfg['instrument']['symbol']}.html")
    Path(out).write_text(report_html(res, f"{strat.name} · {cfg['instrument']['symbol']}"), encoding="utf-8")
    print(f"trades={res['n_trades']}  net={res['net_pnl']:.0f}  PF={res['profit_factor']:.2f}  "
          f"win={res['win_rate']*100:.0f}%  maxDD={res['max_drawdown']:.0f}")
    print(f"rapport → {out}")


def _fetch_bars(cfg) -> pd.DataFrame:
    from broker import Broker
    from ib_async import ContFuture
    b = Broker(cfg); b.connect()
    ins = cfg["instrument"]
    contract = b.contract
    if ins["sec_type"].upper() == "FUT":                       # continuous data for the backtest
        contract = ContFuture(ins["symbol"], ins.get("exchange", "CME"),
                              currency=ins.get("currency", "USD"))
        b.ib.qualifyContracts(contract)
    dur = {"min": "10 D", "hour": "1 Y", "day": "8 Y"}
    key = next((k for k in dur if k in cfg["bars"]["size"].lower()), "day")
    bars = b.ib.reqHistoricalData(contract, "", dur[key], cfg["bars"]["size"],
                                  cfg["bars"]["what"], cfg["bars"].get("rth_only", True), 2)
    b.disconnect()
    return pd.DataFrame([(x.date, x.open, x.high, x.low, x.close) for x in bars],
                        columns=["time", "open", "high", "low", "close"])


# ─────────────── lab ───────────────
def cmd_lab(args):
    import lab
    only = _opt(args, "--only")
    out = lab.run(only.split(",") if only else None)
    for r in out["rows"]:
        if "error" in r:
            print(f"  {r['strategy']:16} {r['market']:26} ERR {r['error'][:60]}")
        else:
            print(f"  {r['strategy']:16} {r['market']:26} n={r['n_trades']:>4} "
                  f"PF={r['pf']:>5} WR={r['wr']:>5}% RR={r['rr']:>5}")
    print(f"\nrapport → {ROOT / 'lab_report.html'}")


# ─────────────── test ───────────────
def cmd_test(_args):
    import subprocess
    raise SystemExit(subprocess.call([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")]))


# ─────────────── journal ───────────────
def cmd_journal(args):
    from journal import sync, whoami
    cfg = load_cfg(_opt(args, "--config"))
    if "--whoami" in args:
        whoami(cfg)
        return
    n = sync(cfg)
    print(f"{n} trade(s) synchronisé(s)")


# ─────────────── live ───────────────
def cmd_live(args):
    from engine import Engine
    cfg = load_cfg(_opt(args, "--config"))
    dry = "--dry" in args
    if cfg["mode"] == "live":
        if not CONFIRM.exists():
            raise SystemExit(f"mode live refusé : crée {CONFIRM.name} pour confirmer.")
    else:
        # force a paper port if someone left mode=paper but a live port set
        if int(cfg["ib"]["port"]) in (7496, 4001):
            print("AVERTISSEMENT: mode=paper mais port live. Utilise 7497/4002 pour du vrai paper.")
    from journal import sync as jsync
    sync_times = [dt.time.fromisoformat(t) for t in cfg["journal"].get("sync_times", [])]
    fired: set[str] = set()
    backoff = 5
    while True:
        try:
            eng = Engine(cfg)
            eng.broker.dry = dry
            _pump(eng, cfg, sync_times, fired, jsync)
            backoff = 5
        except KeyboardInterrupt:
            print("arrêt manuel"); eng.broker.disconnect(); return
        except Exception as e:  # noqa
            print(f"[{dt.datetime.now():%H:%M:%S}] superviseur: {type(e).__name__}: {e} — retry {backoff}s")
            try:
                eng.broker.disconnect()
            except Exception:
                pass
            time.sleep(backoff)
            backoff = min(backoff * 2, 300)


def _pump(eng, cfg, sync_times, fired, jsync):
    """Run the engine, interleaving the scheduled journal sync (2×/day)."""
    eng.start()
    while True:
        eng.tick(3)
        now = dt.datetime.now()
        for st in sync_times:
            tag = f"{now:%Y-%m-%d}-{st}"
            if now.time() >= st and tag not in fired:
                fired.add(tag)
                try:
                    jsync(cfg)
                except Exception as e:  # noqa
                    print(f"[journal] échec: {e}")


# ─────────────── dispatch ───────────────
def _opt(args, name):
    return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else None


def main():
    cmds = {"backtest": cmd_backtest, "lab": cmd_lab, "test": cmd_test,
            "journal": cmd_journal, "live": cmd_live}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        raise SystemExit(__doc__)
    cmds[sys.argv[1]](sys.argv[2:])


if __name__ == "__main__":
    main()
