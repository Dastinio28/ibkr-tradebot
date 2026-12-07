"""Push closed round-turn trades into the Tradeframe journal via the Firestore REST
API (the gRPC firebase-admin client is blocked by this machine's app-control
policy — same Microsoft-Store-Python pitfall). Auth = the project's service
account. Idempotent: only pushed=0 rows are sent, each marked once written.
Schedule: 2×/day from run.py."""
from __future__ import annotations
import datetime as dt

import requests
import google.oauth2.service_account as _sa
import google.auth.transport.requests as _tr

from store import Store

PROJECT = "mon-trading-journal"
FS = f"https://firestore.googleapis.com/v1/projects/{PROJECT}/databases/(default)/documents"
IDTK = f"https://identitytoolkit.googleapis.com/v1/projects/{PROJECT}"
SCOPES = ["https://www.googleapis.com/auth/datastore",
          "https://www.googleapis.com/auth/firebase",
          "https://www.googleapis.com/auth/identitytoolkit"]


# ── typed-value codec ──
def _v(x):
    if x is None:
        return {"nullValue": None}
    if isinstance(x, bool):
        return {"booleanValue": x}
    if isinstance(x, int):
        return {"integerValue": str(x)}
    if isinstance(x, float):
        return {"doubleValue": x}
    return {"stringValue": str(x)}


def _fields(d: dict) -> dict:
    return {"fields": {k: _v(v) for k, v in d.items()}}


class _Fs:
    def __init__(self, sa_path: str):
        cred = _sa.Credentials.from_service_account_file(sa_path, scopes=SCOPES)
        cred.refresh(_tr.Request())
        self.s = requests.Session()
        self.s.headers["Authorization"] = f"Bearer {cred.token}"

    def list_users(self) -> list[dict]:
        """Le service account (provisionné pour la facturation) n'a pas le droit
        Auth admin → pas de lookup par email. On liste les users Firestore pour
        que Dastan identifie le sien (commande `run.py journal --whoami`)."""
        r = self.s.get(f"{FS}/users", timeout=20)
        r.raise_for_status()
        out = []
        for doc in r.json().get("documents", []):
            uid = doc["name"].split("/")[-1]
            ra = self.s.get(f"{FS}/users/{uid}/accounts", timeout=20)
            accs = [a.get("fields", {}).get("name", {}).get("stringValue", "?")
                    for a in ra.json().get("documents", [])]
            out.append(dict(uid=uid, accounts=accs))
        return out

    def account_id(self, uid: str, name: str) -> str:
        base = f"{FS}/users/{uid}/accounts"
        r = self.s.get(base, timeout=20)
        r.raise_for_status()
        for doc in r.json().get("documents", []):
            if doc.get("fields", {}).get("name", {}).get("stringValue") == name:
                return doc["name"].split("/")[-1]
        r = self.s.post(base, json=_fields(dict(
            name=name, colour="#3b82f6", accountType="live")), timeout=20)
        r.raise_for_status()
        return r.json()["name"].split("/")[-1]

    def add_trade(self, uid: str, acc: str, doc: dict):
        r = self.s.post(f"{FS}/users/{uid}/accounts/{acc}/trades",
                        json=_fields(doc), timeout=20)
        r.raise_for_status()


def _doc(t: dict, mult: int) -> dict:
    e = dt.datetime.utcfromtimestamp(t["entry_ts"])
    x = dt.datetime.utcfromtimestamp(t["exit_ts"])
    qty = int(t["qty"])
    gross = round(float(t["pnl"]) * mult, 4)
    comm = round(float(t["commission"] or 0.0), 4)
    net = round(gross - comm, 4)
    return {
        "date": e.strftime("%Y/%m/%d"), "time": e.strftime("%H:%M"),
        "asset": t["symbol"].upper(), "type": "STOCK", "instrument": "",
        "dir": t["dir"], "entry": round(float(t["entry_px"]), 4),
        "exit": round(float(t["exit_px"]), 4), "sl": 0.0, "tp": 0.0,
        "qty": qty, "leverage": 0.0, "commission": comm,
        "pnlGross": gross, "pnl": net, "rr": 0.0,
        "dur": round((x - e).total_seconds() / 60.0, 1), "session": "",
        "status": "CLOSED", "exitDate": x.strftime("%Y/%m/%d"),
        "curPrice": 0.0, "invested": round(float(t["entry_px"]) * qty * mult, 2),
        "lesson": "OTHER", "emotion": "",
        "notes": f"Auto · {t.get('strategy', 'bot')} · sortie {t.get('reason', '')}",
        "image": None,
        "result": "WIN" if net > 0 else ("LOSS" if net < 0 else "BREAKEVEN"),
        "holdDays": 0,
        "ts": {"__ts__": x.strftime("%Y-%m-%dT%H:%M:%SZ")},
    }


def whoami(cfg: dict):
    fs = _Fs(cfg["journal"]["service_account"])
    for u in fs.list_users():
        print(f"{u['uid']}   comptes: {', '.join(u['accounts']) or '(aucun)'}")
    print("\n→ mets ton uid dans config.yaml sous journal.uid")


def sync(cfg: dict) -> int:
    j = cfg["journal"]
    if not j.get("enabled"):
        return 0
    if not j.get("uid"):
        raise RuntimeError("journal.uid vide dans config.yaml — lance `run.py journal --whoami`")
    st = Store(cfg["paths"]["db"])
    rows = st.unpushed_trades()
    if not rows:
        return 0
    fs = _Fs(j["service_account"])
    uid = j["uid"]
    acc = fs.account_id(uid, j["account_name"])
    ins = cfg["instrument"]
    mult = int(ins.get("multiplier", 1) or 1) if ins["sec_type"] == "FUT" else 1
    sent = 0
    for t in rows:
        doc = _doc(t, mult)
        ts = doc.pop("ts")["__ts__"]
        payload = {"fields": {k: _v(v) for k, v in doc.items()}}
        payload["fields"]["ts"] = {"timestampValue": ts}
        r = fs.s.post(f"{FS}/users/{uid}/accounts/{acc}/trades", json=payload, timeout=20)
        r.raise_for_status()
        st.mark_pushed(t["id"])
        sent += 1
    print(f"[journal] {sent} trade(s) → Tradeframe ({j['account_name']})")
    return sent
