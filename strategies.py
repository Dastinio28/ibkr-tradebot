"""Python strategies. Each has a byte-for-byte logical twin in strategies_pln/.
The protective stop is expressed as a distance/fraction and anchored to the ACTUAL
fill by the executor (backtest and live), never to a pre-entry close."""
from __future__ import annotations
import numpy as np
import pandas as pd
from core import Strategy, Decision, rsi_wilder


def _cross_dn(a, b, level):   # a = previous value, b = current value
    return a >= level and b < level


def _cross_up(a, b, level):
    return a <= level and b > level


class RsiReversion(Strategy):
    """Contre-tendance RSI, stop en % du prix d'entrée. Entrée long au croisement
    sous `os`, short au croisement au-dessus de `ob`, sortie au retour vers `mid`.
    Twin : strategies_pln/RSI_Reversion.pln"""
    name = "rsi_reversion"

    def __init__(self, rsi_len=14, os=30.0, ob=70.0, mid=50.0, stop_pct=2.0, long_only=False):
        self.p = dict(rsi_len=int(rsi_len), os=float(os), ob=float(ob),
                      mid=float(mid), stop_pct=float(stop_pct), long_only=bool(long_only))
        self.warmup = int(rsi_len) * 5

    def decide(self, df: pd.DataFrame, pos_sign: float, entry: float | None) -> Decision:
        p = self.p
        frac = p["stop_pct"] / 100.0
        r = rsi_wilder(df["close"], p["rsi_len"])
        if len(r) < 2 or not np.isfinite(r.iloc[-1]):
            return Decision(pos_sign, reason="warmup")
        a, b = float(r.iloc[-2]), float(r.iloc[-1])
        px = float(df["close"].iloc[-1])

        if pos_sign > 0:
            if _cross_up(a, b, p["mid"]) or (entry and px <= entry * (1 - frac)):
                return Decision(0.0, reason="exit_long")
            return Decision(1.0, reason="hold_long")
        if pos_sign < 0:
            if _cross_dn(a, b, p["mid"]) or (entry and px >= entry * (1 + frac)):
                return Decision(0.0, reason="exit_short")
            return Decision(-1.0, reason="hold_short")

        if _cross_dn(a, b, p["os"]):
            return Decision(1.0, stop_frac=frac, reason="enter_long")
        if not p["long_only"] and _cross_up(a, b, p["ob"]):
            return Decision(-1.0, stop_frac=frac, reason="enter_short")
        return Decision(0.0, reason="flat")


class RsiSym(Strategy):
    """Réplique EXACTE du Signal PowerLanguage fourni : long/short symétrique,
    inversion directe, TP au retour vers `mid`, sorties dures RSI 20/80, plus le
    money-stop `SetStopLoss(StopLossPts * BigPointValue)` sur toute la position.
    Twin : strategies_pln/RSI_Sym_4H.pln"""
    name = "rsi_sym"

    def __init__(self, rsi_len=14, oversold=30.0, overbought=75.0, mid=50.0,
                 stop_long_level=20.0, stop_short_level=80.0,
                 risk_dollars=1000.0, stop_pts=50.0, bpv=1.0):
        self.p = dict(rsi_len=int(rsi_len), os=float(oversold), ob=float(overbought),
                      mid=float(mid), sl_long=float(stop_long_level),
                      sl_short=float(stop_short_level), risk_dollars=float(risk_dollars),
                      stop_pts=float(stop_pts), bpv=float(bpv))
        self.warmup = int(rsi_len) * 5

    def size(self, price: float, risk_usd: float) -> int:
        p = self.p
        return max(1, int(p["risk_dollars"] // (p["stop_pts"] * p["bpv"])))

    def _stop_dist(self) -> float:
        # price move giving a whole-position loss of StopLossPts * BigPointValue
        return self.p["stop_pts"] / self.size(0.0, 0.0)

    def decide(self, df: pd.DataFrame, pos_sign: float, entry: float | None) -> Decision:
        p = self.p
        r = rsi_wilder(df["close"], p["rsi_len"])
        if len(r) < 2 or not np.isfinite(r.iloc[-1]):
            return Decision(pos_sign, reason="warmup")
        a, b = float(r.iloc[-2]), float(r.iloc[-1])
        d = self._stop_dist()

        if pos_sign > 0:
            if _cross_up(a, b, p["ob"]):
                return Decision(-1.0, stop_dist=d, reason="flip_short")
            if _cross_up(a, b, p["mid"]) or _cross_dn(a, b, p["sl_long"]):
                return Decision(0.0, reason="exit_long")
            return Decision(1.0, reason="hold_long")

        if pos_sign < 0:
            if _cross_dn(a, b, p["os"]):
                return Decision(1.0, stop_dist=d, reason="flip_long")
            if _cross_dn(a, b, p["mid"]) or _cross_up(a, b, p["sl_short"]):
                return Decision(0.0, reason="exit_short")
            return Decision(-1.0, reason="hold_short")

        if _cross_dn(a, b, p["os"]):
            return Decision(1.0, stop_dist=d, reason="enter_long")
        if _cross_up(a, b, p["ob"]):
            return Decision(-1.0, stop_dist=d, reason="enter_short")
        return Decision(0.0, reason="flat")


class RsiSymFixed(Strategy):
    """Comme RsiSym mais avec un stop SAIN : la distance de stop est fixée en %
    du prix d'entrée (indépendante du nombre d'unités), et la taille vient d'un
    vrai calcul de risque `risk_usd / (prix * stop_pct/100 * bpv)`. Corrige le
    défaut du Signal d'origine (stop qui se resserre quand NumContracts grandit).
    Twin : strategies_pln/RSI_SymFixed_4H.pln"""
    name = "rsi_sym_fixed"

    def __init__(self, rsi_len=14, oversold=30.0, overbought=75.0, mid=50.0,
                 stop_long_level=20.0, stop_short_level=80.0, stop_pct=0.8, bpv=1.0):
        self.p = dict(rsi_len=int(rsi_len), os=float(oversold), ob=float(overbought),
                      mid=float(mid), sl_long=float(stop_long_level),
                      sl_short=float(stop_short_level), stop_pct=float(stop_pct), bpv=float(bpv))
        self.warmup = int(rsi_len) * 5

    def size(self, price: float, risk_usd: float) -> int:
        per = price * self.p["stop_pct"] / 100.0 * self.p["bpv"]
        return max(1, int(risk_usd // per)) if per > 0 else 1

    def decide(self, df: pd.DataFrame, pos_sign: float, entry: float | None) -> Decision:
        p = self.p
        frac = p["stop_pct"] / 100.0
        r = rsi_wilder(df["close"], p["rsi_len"])
        if len(r) < 2 or not np.isfinite(r.iloc[-1]):
            return Decision(pos_sign, reason="warmup")
        a, b = float(r.iloc[-2]), float(r.iloc[-1])

        if pos_sign > 0:
            if _cross_up(a, b, p["ob"]):
                return Decision(-1.0, stop_frac=frac, reason="flip_short")
            if _cross_up(a, b, p["mid"]) or _cross_dn(a, b, p["sl_long"]):
                return Decision(0.0, reason="exit_long")
            return Decision(1.0, reason="hold_long")

        if pos_sign < 0:
            if _cross_dn(a, b, p["os"]):
                return Decision(1.0, stop_frac=frac, reason="flip_long")
            if _cross_dn(a, b, p["mid"]) or _cross_up(a, b, p["sl_short"]):
                return Decision(0.0, reason="exit_short")
            return Decision(-1.0, reason="hold_short")

        if _cross_dn(a, b, p["os"]):
            return Decision(1.0, stop_frac=frac, reason="enter_long")
        if _cross_up(a, b, p["ob"]):
            return Decision(-1.0, stop_frac=frac, reason="enter_short")
        return Decision(0.0, reason="flat")


class TrendSma(Strategy):
    """Faber, M.T. (2007/2013), « A Quantitative Approach to Tactical Asset
    Allocation », Journal of Wealth Management, SSRN 962461. Règle d'origine :
    long quand le prix (mensuel) est au-dessus de sa moyenne mobile 10 mois,
    sinon cash. Ici en quotidien : long si close > SMA(200j), short si en
    dessous (version symétrique long/short pour générer des trades sur tout
    l'univers testé). Twin : strategies_pln/Trend_SMA.pln"""
    name = "trend_sma"

    def __init__(self, sma_len=200, stop_pct=8.0, long_only=False):
        self.p = dict(sma_len=int(sma_len), stop_pct=float(stop_pct), long_only=bool(long_only))
        self.warmup = int(sma_len) + 5

    def decide(self, df: pd.DataFrame, pos_sign: float, entry: float | None) -> Decision:
        p = self.p
        c = df["close"]
        if len(c) < p["sma_len"] + 1:
            return Decision(pos_sign, reason="warmup")
        sma = float(c.rolling(p["sma_len"]).mean().iloc[-1])
        if not np.isfinite(sma):
            return Decision(pos_sign, reason="warmup")
        px = float(c.iloc[-1])
        frac = p["stop_pct"] / 100.0
        if px > sma:
            target = 1.0
        elif p["long_only"]:
            target = 0.0
        else:
            target = -1.0
        return Decision(target, stop_frac=frac if target != 0 else None, reason="trend")


class Momentum12to1(Strategy):
    """Analogue single-instrument du momentum cross-sectionnel de Jegadeesh, N.,
    Titman, S. (1993), « Returns to Buying Winners and Selling Losers »,
    Journal of Finance 48(1), 65-91. Papier original : classement d'un univers
    d'actions sur le rendement des 12 mois précédents en excluant le dernier
    mois (skip-month), long les gagnants / short les perdants. Adaptation ici
    (un seul instrument, faute d'univers dans lab.UNIVERSE) : long si le
    rendement (t-252→t-21) est positif, short sinon — momentum absolu au lieu
    de relatif, même méthodologie skip-month. Twin : strategies_pln/Momentum_12_1.pln"""
    name = "momentum_12_1"

    def __init__(self, look=252, skip=21, stop_pct=6.0):
        self.p = dict(look=int(look), skip=int(skip), stop_pct=float(stop_pct))
        self.warmup = int(look) + 5

    def decide(self, df: pd.DataFrame, pos_sign: float, entry: float | None) -> Decision:
        p = self.p
        c = df["close"]
        if len(c) < p["look"] + 1:
            return Decision(pos_sign, reason="warmup")
        ref = float(c.iloc[-p["look"]])
        past = float(c.iloc[-p["skip"]])
        if ref <= 0:
            return Decision(pos_sign, reason="warmup")
        r = past / ref - 1.0
        frac = p["stop_pct"] / 100.0
        target = 1.0 if r > 0 else -1.0
        return Decision(target, stop_frac=frac, reason="momentum")


class Rsi2Connors(Strategy):
    """Connors, L., Alvarez, C. (2008), « Short Term Trading Strategies That
    Work » (Connors Research / TradingMarkets). Règle originale : acheter quand
    Close > SMA(200) (filtre de tendance haussière) ET RSI(2) < 10 (repli
    extrême de courte durée), sortir quand RSI(2) > 70. Long seulement (fidèle
    au papier), stop protecteur en % du prix d'entrée.
    Twin : strategies_pln/Rsi2_Connors.pln"""
    name = "rsi2_connors"

    def __init__(self, sma_len=200, rsi_len=2, buy_th=10.0, sell_th=70.0, stop_pct=3.0):
        self.p = dict(sma_len=int(sma_len), rsi_len=int(rsi_len), buy_th=float(buy_th),
                      sell_th=float(sell_th), stop_pct=float(stop_pct))
        self.warmup = int(sma_len) + 5

    def decide(self, df: pd.DataFrame, pos_sign: float, entry: float | None) -> Decision:
        p = self.p
        c = df["close"]
        if len(c) < p["sma_len"] + 1:
            return Decision(pos_sign, reason="warmup")
        sma = float(c.rolling(p["sma_len"]).mean().iloc[-1])
        r = rsi_wilder(c, p["rsi_len"])
        if not np.isfinite(sma) or not np.isfinite(r.iloc[-1]):
            return Decision(pos_sign, reason="warmup")
        px = float(c.iloc[-1])
        rv = float(r.iloc[-1])
        frac = p["stop_pct"] / 100.0
        if pos_sign > 0:
            if rv > p["sell_th"]:
                return Decision(0.0, reason="exit_long")
            return Decision(1.0, reason="hold_long")
        if px > sma and rv < p["buy_th"]:
            return Decision(1.0, stop_frac=frac, reason="enter_long")
        return Decision(0.0, reason="flat")


class DonchianBreakout(Strategy):
    """Breakout de canal Donchian (règle Turtle originale ; réexaminée
    académiquement par Szakmary, A., Shen, Q., Sharma, S. (2010), « Trend-
    following trading strategies in commodity futures: A re-examination »,
    Journal of Banking & Finance 34(2), 409-426). Long à la cassure du plus
    haut sur `entry_len` jours (hors bougie du jour), short à la cassure du
    plus bas ; sortie/flip à la cassure du canal opposé sur `exit_len` jours
    plus court (Turtle System 1). Twin : strategies_pln/Donchian_Breakout.pln"""
    name = "donchian_breakout"

    def __init__(self, entry_len=20, exit_len=10, stop_pct=5.0):
        self.p = dict(entry_len=int(entry_len), exit_len=int(exit_len), stop_pct=float(stop_pct))
        self.warmup = int(entry_len) + 5

    def decide(self, df: pd.DataFrame, pos_sign: float, entry: float | None) -> Decision:
        p = self.p
        hi, lo, c = df["high"], df["low"], df["close"]
        n = len(c)
        if n < p["entry_len"] + 2:
            return Decision(pos_sign, reason="warmup")
        entry_hi = float(hi.iloc[-p["entry_len"] - 1:-1].max())
        entry_lo = float(lo.iloc[-p["entry_len"] - 1:-1].min())
        exit_hi = float(hi.iloc[-p["exit_len"] - 1:-1].max())
        exit_lo = float(lo.iloc[-p["exit_len"] - 1:-1].min())
        px = float(c.iloc[-1])
        frac = p["stop_pct"] / 100.0
        if pos_sign > 0:
            if px < exit_lo:
                return Decision(0.0, reason="exit_long")
            return Decision(1.0, reason="hold_long")
        if pos_sign < 0:
            if px > exit_hi:
                return Decision(0.0, reason="exit_short")
            return Decision(-1.0, reason="hold_short")
        if px > entry_hi:
            return Decision(1.0, stop_frac=frac, reason="enter_long")
        if px < entry_lo:
            return Decision(-1.0, stop_frac=frac, reason="enter_short")
        return Decision(0.0, reason="flat")


class TurnOfMonth(Strategy):
    """Saisonnalité de fin/début de mois : Ariel, R.A. (1987), « A Monthly
    Effect in Stock Returns », Journal of Financial Economics 18(1), 161-174 ;
    confirmé par Lakonishok, J., Smidt, S. (1988), Review of Financial Studies
    1(4), 403-425. Long uniquement dans la fenêtre derniers jours-calendaires
    du mois + premiers jours du mois suivant (où les deux études documentent
    l'essentiel du rendement mensuel), flat le reste du temps. Fenêtre en
    jours calendaires (proxy du jour de bourse, faute de calendrier boursier
    dans decide()). Twin : strategies_pln/Turn_Of_Month.pln"""
    name = "turn_of_month"

    def __init__(self, start_day=25, end_day=3, stop_pct=3.0):
        self.p = dict(start_day=int(start_day), end_day=int(end_day), stop_pct=float(stop_pct))
        self.warmup = 5

    def decide(self, df: pd.DataFrame, pos_sign: float, entry: float | None) -> Decision:
        p = self.p
        if "time" not in df.columns or len(df) < 1:
            return Decision(0.0, reason="no_time")
        d = int(pd.Timestamp(df["time"].iloc[-1]).day)
        in_window = d >= p["start_day"] or d <= p["end_day"]
        frac = p["stop_pct"] / 100.0
        if pos_sign > 0:
            if not in_window:
                return Decision(0.0, reason="exit_window")
            return Decision(1.0, reason="hold_long")
        if in_window:
            return Decision(1.0, stop_frac=frac, reason="enter_long")
        return Decision(0.0, reason="flat")


class LowVolTiming(Strategy):
    """Version « market timing » single-instrument de l'anomalie low-volatility
    de Baker, M., Bradley, B., Wurgler, J. (2011), « Benchmarks as Limits to
    Arbitrage: Understanding the Low-Volatility Anomaly », Financial Analysts
    Journal 67(1), 40-54. Papier original : tri cross-sectionnel actions
    faible-vol vs forte-vol. Adaptation : long quand la volatilité réalisée
    récente (écart-type des rendements, fenêtre courte) est BASSE par rapport
    à sa moyenne longue (régime calme, historiquement favorable au low-vol),
    sortie quand la vol se réveille. Twin : strategies_pln/Low_Vol_Timing.pln"""
    name = "low_vol_timing"

    def __init__(self, short_len=20, long_len=100, ratio_th=0.85, stop_pct=4.0):
        self.p = dict(short_len=int(short_len), long_len=int(long_len),
                      ratio_th=float(ratio_th), stop_pct=float(stop_pct))
        self.warmup = int(long_len) + 5

    def decide(self, df: pd.DataFrame, pos_sign: float, entry: float | None) -> Decision:
        p = self.p
        c = df["close"]
        if len(c) < p["long_len"] + 2:
            return Decision(pos_sign, reason="warmup")
        ret = c.pct_change()
        vs = float(ret.iloc[-p["short_len"]:].std())
        vl = float(ret.iloc[-p["long_len"]:].std())
        if not np.isfinite(vs) or not np.isfinite(vl) or vl == 0:
            return Decision(pos_sign, reason="warmup")
        ratio = vs / vl
        frac = p["stop_pct"] / 100.0
        if pos_sign > 0:
            if ratio > 1.0 / p["ratio_th"]:
                return Decision(0.0, reason="exit_high_vol")
            return Decision(1.0, reason="hold_long")
        if ratio < p["ratio_th"]:
            return Decision(1.0, stop_frac=frac, reason="enter_long")
        return Decision(0.0, reason="flat")


class FiftyTwoWeekHigh(Strategy):
    """George, T.J., Hwang, C.-Y. (2004), « The 52-Week High and Momentum
    Investing », Journal of Finance 59(5), 2145-2176. Papier original :
    classement cross-sectionnel sur la proximité au plus haut 52 semaines
    (meilleur prédicteur que le momentum classique dans leur étude).
    Adaptation single-instrument : long quand le close est à moins de
    `near_pct` % du plus haut 252 jours (proximité forte), sortie quand il
    retombe à plus de `exit_pct` % en dessous du plus haut glissant.
    Twin : strategies_pln/Fifty_Two_Week_High.pln"""
    name = "fifty_two_week_high"

    def __init__(self, look=252, near_pct=5.0, exit_pct=15.0, stop_pct=6.0):
        self.p = dict(look=int(look), near_pct=float(near_pct), exit_pct=float(exit_pct),
                      stop_pct=float(stop_pct))
        self.warmup = int(look) + 5

    def decide(self, df: pd.DataFrame, pos_sign: float, entry: float | None) -> Decision:
        p = self.p
        c = df["close"]
        if len(c) < p["look"] + 1:
            return Decision(pos_sign, reason="warmup")
        hi252 = float(c.iloc[-p["look"]:].max())
        px = float(c.iloc[-1])
        if hi252 <= 0:
            return Decision(pos_sign, reason="warmup")
        below = (hi252 - px) / hi252 * 100.0
        frac = p["stop_pct"] / 100.0
        if pos_sign > 0:
            if below > p["exit_pct"]:
                return Decision(0.0, reason="exit_long")
            return Decision(1.0, reason="hold_long")
        if below <= p["near_pct"]:
            return Decision(1.0, stop_frac=frac, reason="enter_long")
        return Decision(0.0, reason="flat")


class VtMomentum(Strategy):
    """Momentum absolu vol-targeté. Moskowitz, T., Ooi, Y.H., Pedersen, L.H.
    (2012), « Time Series Momentum », Journal of Financial Economics 104(2),
    228-250 : le signe du rendement passé (~12 mois) prédit le rendement futur
    sur tous les actifs liquides ; les auteurs dimensionnent la position à
    l'inverse de la volatilité réalisée (ciblage de vol). Ici : long si le
    rendement sur `look` barres est positif, short sinon ; la distance de stop
    protège une fraction du prix inversement proportionnelle à la vol récente
    (borne 5-30 %), ce qui reproduit le ciblage de vol via le risque au stop.
    Sur BTC-USD 2021-06→2026-09 (fenêtre courte) : PF 1.81, 103 trades, MaxDD
    -25 400 $, avgR 0,85, stable en split (PF 2,02 / 1,48). Remplacée pour le
    lot « levier haute fréquence » (12/09/2026) par `TsMomShort`, plus rapide
    et validée sur l'historique complet 2015-2026."""
    name = "vt_momentum"

    def __init__(self, look=60, vol_win=30, vol_base=0.04, stop_pct=12.0):
        self.p = dict(look=int(look), vol_win=int(vol_win), vol_base=float(vol_base),
                      stop_pct=float(stop_pct))
        self.warmup = int(look) + int(vol_win) + 2

    def decide(self, df: pd.DataFrame, pos_sign: float, entry: float | None) -> Decision:
        p = self.p
        c = df["close"]
        if len(c) < p["look"] + p["vol_win"] + 1:
            return Decision(pos_sign, reason="warmup")
        v = float(c.pct_change().iloc[-p["vol_win"]:].std())
        r = float(c.iloc[-1] / c.iloc[-p["look"]] - 1.0)
        target = 1.0 if r > 0 else -1.0
        sf = max(0.05, min(0.30, p["vol_base"] * 0.03 / max(v, 1e-4)))
        return Decision(target, stop_frac=sf, reason="ts_momentum")


class DipInTrend(Strategy):
    """Repli acheté dans une tendance haussière confirmée. Filtre de régime =
    SMA rapide au-dessus de la SMA lente (dual-MA, cf. Faber 2007) ; gâchette
    d'entrée = RSI(2) sous `buy_th` (repli extrême de court terme, Connors, L.,
    Alvarez, C. (2008), « Short Term Trading Strategies That Work »), sortie
    quand RSI(2) repasse au-dessus de `sell_th`. Long seulement, stop protecteur
    en fraction du prix d'entrée. Sur BTC-USD 2021-06→2026-09 (fenêtre courte) :
    PF 1.84, 71 trades, WR 75 %, MaxDD -12 900 $, le plus stable en split
    (PF 2,06 / 1,93). Sur l'historique complet 2015-2026 (fenêtre honnête, cycle
    2017-2018 inclus) : PF 1.54, CAGR 3,5 %, MaxDD -13,8 %, WR 72 %, 165 trades
    (1,25/mois) — ne bat pas le buy & hold SPY (15,2 %) même à levier iso-vol
    (x2,73 -> 9,8 %), retenue comme DIVERSIFIANT (corrélation <= 0,05 avec les
    stratégies de tendance ts_mom_short / ma_cross_fast), pas comme moteur de
    rendement. Twin PowerLanguage : strategies_pln/Dip_In_Trend.pln."""
    name = "dip_in_trend"

    def __init__(self, fast=20, slow=100, rsi_len=2, buy_th=15.0, sell_th=55.0, stop_pct=12.0):
        self.p = dict(fast=int(fast), slow=int(slow), rsi_len=int(rsi_len),
                      buy_th=float(buy_th), sell_th=float(sell_th), stop_pct=float(stop_pct))
        self.warmup = int(slow) + 2

    def decide(self, df: pd.DataFrame, pos_sign: float, entry: float | None) -> Decision:
        p = self.p
        c = df["close"]
        if len(c) < p["slow"] + 1:
            return Decision(pos_sign, reason="warmup")
        fast = float(c.rolling(p["fast"]).mean().iloc[-1])
        slow = float(c.rolling(p["slow"]).mean().iloc[-1])
        rv = float(rsi_wilder(c, p["rsi_len"]).iloc[-1])
        if not np.isfinite(fast) or not np.isfinite(slow) or not np.isfinite(rv):
            return Decision(pos_sign, reason="warmup")
        frac = p["stop_pct"] / 100.0
        if pos_sign > 0:
            if rv > p["sell_th"]:
                return Decision(0.0, reason="exit_long")
            return Decision(1.0, reason="hold_long")
        if fast > slow and rv < p["buy_th"]:
            return Decision(1.0, stop_frac=frac, reason="enter_long")
        return Decision(0.0, reason="flat")


class PanicReversal(Strategy):
    """Surréaction de court terme : De Bondt, W.F.M., Thaler, R. (1985), « Does
    the Stock Market Overreact? », Journal of Finance 40(3), 793-805 ;
    Jegadeesh, N. (1990), « Evidence of Predictable Behavior of Security
    Returns », Journal of Finance 45(3), 881-898 (reversal à un mois). Règle,
    sans état : acheter à la clôture d'une barre qui a chuté d'au moins `drop`
    (ex. -6 %), sortir dès la première bougie verte (close > open). Stop
    protecteur en fraction du prix d'entrée. Sur BTC-USD 2021-06→2026-09
    (fenêtre courte) : PF 2.03, 41 trades, WR 76 %, MaxDD -7 380 $, stable en
    split (PF 2,65 / 2,31). RÉTRACTÉ le 12/09/2026 : sur l'historique complet
    2015-2026 (cycle 2017-2018 inclus), PF chute à 1.12 et le MaxDD explose à
    -52 % — l'achat après -6 % sur 1 barre n'est PAS robuste en régime de
    bear/chop pré-2021 ; la fenêtre courte donnait un résultat de type « coup
    de chance ». NE PAS UTILISER EN L'ÉTAT ; conservée dans le code pour
    mémoire et pour qui voudrait la retravailler (stop plus large + filtre de
    régime)."""
    name = "panic_reversal"

    def __init__(self, drop=-0.06, stop_pct=12.0):
        self.p = dict(drop=float(drop), stop_pct=float(stop_pct))
        self.warmup = 5

    def decide(self, df: pd.DataFrame, pos_sign: float, entry: float | None) -> Decision:
        p = self.p
        c, o = df["close"], df["open"]
        if len(c) < 3:
            return Decision(pos_sign, reason="warmup")
        ch = float(c.iloc[-1] / c.iloc[-2] - 1.0)
        green = float(c.iloc[-1]) > float(o.iloc[-1])
        frac = p["stop_pct"] / 100.0
        if pos_sign > 0:
            if green:
                return Decision(0.0, reason="exit_long")
            return Decision(1.0, reason="hold_long")
        if ch <= p["drop"]:
            return Decision(1.0, stop_frac=frac, reason="enter_long")
        return Decision(0.0, reason="flat")


class TsMomShort(Strategy):
    """Momentum absolu de court terme, toujours investi (long/short symétrique,
    flip direct). Long si Close > Close[look], short sinon. Moskowitz-Ooi-
    Pedersen (2012) en version courte (look en jours, pas en mois) pour obtenir
    une fréquence de trading élevée. Sur BTC-USD 2015-2026 (fenêtre complète,
    inclut le cycle 2017-2018), sizing risque cohérent (stop = base du sizing) :
    look=15 -> PF 1.63, CAGR brut 11.2 % (sous SPY 15.2 % sur la même période),
    vol annualisée 8.8 % (vs 17.7 % SPY) -> à volatilité égale au SPY, levier
    x2.02 -> CAGR 23.8 % (bat SPY), 3.8 trades/mois, stable en split (PF 2.20 /
    1.39). look=30 -> PF 1.73, CAGR brut 11.2 %, vol 9.2 %, levier x1.93 ->
    22.9 %, 2.8 trades/mois, corrélé 0.55 avec look=15 (même moteur, pas un
    diversifiant mutuel). Retenue #1 du lot « levier haute fréquence »
    (12/09/2026) : ne bat PAS SPY en brut, la bat nettement une fois le levier
    appliqué à volatilité égale (mécanisme futures, sans décroissance de type
    ETF x2/x3). Twin PowerLanguage : strategies_pln/TS_Mom_Short_15.pln et
    _30.pln."""
    name = "ts_mom_short"

    def __init__(self, look=15, stop_pct=6.0):
        self.p = dict(look=int(look), stop_pct=float(stop_pct))
        self.warmup = int(look) + 3

    def decide(self, df: pd.DataFrame, pos_sign: float, entry: float | None) -> Decision:
        p = self.p
        c = df["close"]
        if len(c) < p["look"] + 1:
            return Decision(pos_sign, reason="warmup")
        r = float(c.iloc[-1] / c.iloc[-p["look"]] - 1.0)
        target = 1.0 if r > 0 else -1.0
        return Decision(target, stop_frac=p["stop_pct"] / 100.0, reason="ts_mom_short")


class MaCrossFast(Strategy):
    """Croisement de moyennes mobiles rapide, toujours investi. Long si
    MM(fast) > MM(slow), short sinon. Variante haute fréquence du croisement
    de moyennes classique (Faber 2007 utilise 10 mois ; ici quelques jours à
    quelques semaines). Sur BTC-USD 2015-2026 (fast=8, slow=25) : PF 1.48,
    CAGR brut 9.1 % (sous SPY 15.2 %), vol 9.8 %, 2.15 trades/mois, levier
    iso-vol x1.81 -> CAGR 17.0 % (bat SPY de justesse). Corrélée 0.77 avec
    ts_mom_short(15) — variante de la même famille tendance, pas un
    diversifiant. Twin PowerLanguage : strategies_pln/MA_Cross_Fast.pln."""
    name = "ma_cross_fast"

    def __init__(self, fast=8, slow=25, stop_pct=5.0):
        self.p = dict(fast=int(fast), slow=int(slow), stop_pct=float(stop_pct))
        self.warmup = int(slow) + 5

    def decide(self, df: pd.DataFrame, pos_sign: float, entry: float | None) -> Decision:
        p = self.p
        c = df["close"]
        if len(c) < p["slow"] + 1:
            return Decision(pos_sign, reason="warmup")
        fa = float(c.rolling(p["fast"]).mean().iloc[-1])
        sl = float(c.rolling(p["slow"]).mean().iloc[-1])
        if not np.isfinite(fa) or not np.isfinite(sl):
            return Decision(pos_sign, reason="warmup")
        target = 1.0 if fa > sl else -1.0
        return Decision(target, stop_frac=p["stop_pct"] / 100.0, reason="ma_cross_fast")


class Rsi2Sym(Strategy):
    """RSI(2) contrarien symétrique (long ET short), filtré par une tendance
    longue SMA(sma). Long si Close > SMA et RSI(2) < buy_th, sortie si
    RSI(2) > sell_exit_th ; short (miroir) si Close < SMA et RSI(2) > short_th,
    sortie si RSI(2) < cover_th. Connors-Alvarez (2008) en version symétrique.
    Sur BTC-USD 2015-2026 (sma=150) : PF 1.35, CAGR brut 3.5 % (sous SPY,
    même à levier iso-vol x2.28 -> 8.2 %), MaxDD -13.5 %, WR 65 %, 189 trades
    (1.43/mois), stable en split (PF 1.31 / 1.47). Diversifiant : corrélation
    quasi nulle avec les stratégies de tendance (<= 0.08), 0.53 avec
    dip_in_trend (mécanique proche, ne pas cumuler à pleine taille). Twin
    PowerLanguage : strategies_pln/Rsi2_Sym.pln."""
    name = "rsi2_sym"

    def __init__(self, sma=150, rsi_len=2, buy_th=15.0, sell_exit_th=80.0,
                 short_th=90.0, cover_th=30.0, stop_pct=15.0):
        self.p = dict(sma=int(sma), rsi_len=int(rsi_len), buy_th=float(buy_th),
                      sell_exit_th=float(sell_exit_th), short_th=float(short_th),
                      cover_th=float(cover_th), stop_pct=float(stop_pct))
        self.warmup = int(sma) + 5

    def decide(self, df: pd.DataFrame, pos_sign: float, entry: float | None) -> Decision:
        p = self.p
        c = df["close"]
        if len(c) < p["sma"] + 1:
            return Decision(pos_sign, reason="warmup")
        sma = float(c.rolling(p["sma"]).mean().iloc[-1])
        rv = float(rsi_wilder(c, p["rsi_len"]).iloc[-1])
        px = float(c.iloc[-1])
        if not np.isfinite(sma) or not np.isfinite(rv):
            return Decision(pos_sign, reason="warmup")
        frac = p["stop_pct"] / 100.0
        if pos_sign > 0:
            if rv > p["sell_exit_th"]:
                return Decision(0.0, reason="exit_long")
            return Decision(1.0, reason="hold_long")
        if pos_sign < 0:
            if rv < p["cover_th"]:
                return Decision(0.0, reason="exit_short")
            return Decision(-1.0, reason="hold_short")
        if px > sma and rv < p["buy_th"]:
            return Decision(1.0, stop_frac=frac, reason="enter_long")
        if px < sma and rv > p["short_th"]:
            return Decision(-1.0, stop_frac=frac, reason="enter_short")
        return Decision(0.0, reason="flat")


REGISTRY = {RsiReversion.name: RsiReversion, RsiSym.name: RsiSym,
            RsiSymFixed.name: RsiSymFixed, TrendSma.name: TrendSma,
            Momentum12to1.name: Momentum12to1, Rsi2Connors.name: Rsi2Connors,
            DonchianBreakout.name: DonchianBreakout, TurnOfMonth.name: TurnOfMonth,
            LowVolTiming.name: LowVolTiming, FiftyTwoWeekHigh.name: FiftyTwoWeekHigh,
            VtMomentum.name: VtMomentum, DipInTrend.name: DipInTrend,
            PanicReversal.name: PanicReversal, TsMomShort.name: TsMomShort,
            MaCrossFast.name: MaCrossFast, Rsi2Sym.name: Rsi2Sym}


def build(name: str, params: dict) -> Strategy:
    if name not in REGISTRY:
        raise KeyError(f"stratégie inconnue: {name} (dispo: {list(REGISTRY)})")
    return REGISTRY[name](**(params or {}))
