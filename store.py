"""SQLite state: every bar seen, every decision, every order/fill, every round-turn
trade, plus an equity point per bar. Written before AND after each order so a crash
never loses context. Also the source of truth for the Tradeframe journal sync."""
from __future__ import annotations
import json
import sqlite3
import time
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS bars(
  ts INTEGER, symbol TEXT, o REAL, h REAL, l REAL, c REAL, v REAL,
  PRIMARY KEY(ts, symbol));
CREATE TABLE IF NOT EXISTS decisions(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER, symbol TEXT,
  target REAL, stop_price REAL, reason TEXT, pos_before INTEGER);
CREATE TABLE IF NOT EXISTS orders(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER, symbol TEXT, kind TEXT,
  side TEXT, qty INTEGER, limit_price REAL, stop_price REAL,
  ib_order_id INTEGER, status TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS fills(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER, symbol TEXT, side TEXT,
  qty INTEGER, price REAL, commission REAL, ib_exec_id TEXT UNIQUE);
CREATE TABLE IF NOT EXISTS trades(
  id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT, dir TEXT,
  entry_ts INTEGER, entry_px REAL, qty INTEGER,
  exit_ts INTEGER, exit_px REAL, pnl REAL, commission REAL, reason TEXT,
  strategy TEXT, pushed INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS equity(ts INTEGER PRIMARY KEY, value REAL);
CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT);
"""


class Store:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(_SCHEMA)

    # generic
    def set(self, k, v):
        self.db.execute("INSERT INTO kv VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                        (k, json.dumps(v)))

    def get(self, k, default=None):
        r = self.db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        return json.loads(r[0]) if r else default

    # writes
    def bar(self, ts, sym, o, h, l, c, v):
        self.db.execute("INSERT OR IGNORE INTO bars VALUES(?,?,?,?,?,?,?)", (ts, sym, o, h, l, c, v))

    def decision(self, ts, sym, d, pos_before):
        stop = d.stop_dist if d.stop_dist is not None else d.stop_frac
        self.db.execute("INSERT INTO decisions(ts,symbol,target,stop_price,reason,pos_before)"
                        " VALUES(?,?,?,?,?,?)", (ts, sym, d.target, stop, d.reason, pos_before))

    def order(self, **k):
        cols = "ts symbol kind side qty limit_price stop_price ib_order_id status detail".split()
        self.db.execute(f"INSERT INTO orders({','.join(cols)}) VALUES({','.join('?'*len(cols))})",
                        tuple(k.get(c) for c in cols))

    def fill(self, ts, sym, side, qty, price, commission, exec_id):
        self.db.execute("INSERT OR IGNORE INTO fills(ts,symbol,side,qty,price,commission,ib_exec_id)"
                        " VALUES(?,?,?,?,?,?,?)", (ts, sym, side, qty, price, commission, exec_id))

    def trade(self, **k):
        cols = ("symbol dir entry_ts entry_px qty exit_ts exit_px pnl commission reason strategy").split()
        self.db.execute(f"INSERT INTO trades({','.join(cols)}) VALUES({','.join('?'*len(cols))})",
                        tuple(k.get(c) for c in cols))

    def equity_point(self, ts, value):
        self.db.execute("INSERT OR REPLACE INTO equity VALUES(?,?)", (ts, value))

    # journal sync
    def unpushed_trades(self):
        cur = self.db.execute("SELECT id,symbol,dir,entry_ts,entry_px,qty,exit_ts,exit_px,"
                              "pnl,commission,reason,strategy FROM trades WHERE pushed=0 AND exit_ts IS NOT NULL")
        keys = [c[0] for c in cur.description]
        return [dict(zip(keys, row)) for row in cur.fetchall()]

    def mark_pushed(self, trade_id):
        self.db.execute("UPDATE trades SET pushed=1 WHERE id=?", (trade_id,))
