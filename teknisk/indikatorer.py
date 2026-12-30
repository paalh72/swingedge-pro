"""Tekniske indikatorer. Alle regnes ut her, slik at listen og grafen alltid viser samme tall."""

import numpy as np
import pandas as pd


def wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    opp, ned = wilder(d.clip(lower=0), n), wilder(-d.clip(upper=0), n)
    ut = 100 - 100 / (1 + opp / ned.replace(0, np.nan))
    # Ingen nedgang i perioden gir RSI 100. Helt flat kurs gir 50.
    ut = ut.mask((ned == 0) & (opp > 0), 100.0).mask((ned == 0) & (opp == 0), 50.0)
    return ut


def demark(close, high, low):
    """TD Sequential: setup 1-9 og countdown 1-13 for kjøp og salg.

    Setup teller sammenhengende sluttkurser under (over) sluttkursen fire perioder
    tidligere og stopper på 9. Countdown starter når en setup er fullført, og
    startes bare på nytt av en NY fullført setup.
    """
    n = len(close)
    ut = {k: np.zeros(n, dtype=np.int16) for k in ("kjop_setup", "salg_setup", "kjop_cd", "salg_cd")}
    for setup, cd, retning in (("kjop_setup", "kjop_cd", -1), ("salg_setup", "salg_cd", 1)):
        antall, aktiv, teller = 0, False, 0
        motsatt = 0
        for i in range(4, n):
            opp = close[i] > close[i - 4]
            ned = close[i] < close[i - 4]
            treff = opp if retning == 1 else ned
            mot = ned if retning == 1 else opp
            antall = antall + 1 if treff else 0
            motsatt = motsatt + 1 if mot else 0
            if 1 <= antall <= 9:
                ut[setup][i] = antall
            if motsatt == 9:            # motsatt setup fullført: countdown avbrytes
                aktiv, teller = False, 0
            if aktiv:
                ok = close[i] >= high[i - 2] if retning == 1 else close[i] <= low[i - 2]
                if ok:
                    teller += 1
                    ut[cd][i] = teller
                    if teller == 13:
                        aktiv, teller = False, 0
            if antall == 9:
                aktiv, teller = True, 0
    return ut


def beregn(df: pd.DataFrame) -> pd.DataFrame:
    """Legg alle indikatorer til en kursramme med Open, High, Low, Close, Volume."""
    d = df[["Open", "High", "Low", "Close", "Volume"]].astype(float).copy()
    o, h, l, c, v = (d[k] for k in ("Open", "High", "Low", "Close", "Volume"))

    for n in (20, 50, 200):
        d[f"sma{n}"] = c.rolling(n).mean()
    for n in (9, 21):
        d[f"ema{n}"] = c.ewm(span=n, adjust=False, min_periods=n).mean()

    std = c.rolling(20).std(ddof=0)
    d["bb_ovre"], d["bb_nedre"] = d.sma20 + 2 * std, d.sma20 - 2 * std
    bredde = d.bb_ovre - d.bb_nedre
    d["bb_bredde"] = bredde / d.sma20
    d["bb_pst"] = (c - d.bb_nedre) / bredde.replace(0, np.nan) * 100

    d["rsi"] = rsi(c)
    lav, hoy = d.rsi.rolling(14).min(), d.rsi.rolling(14).max()
    d["stoch_k"] = ((d.rsi - lav) / (hoy - lav).replace(0, np.nan) * 100).rolling(3).mean()
    d["stoch_d"] = d.stoch_k.rolling(3).mean()

    d["macd"] = c.ewm(span=12, adjust=False, min_periods=12).mean() - c.ewm(span=26, adjust=False, min_periods=26).mean()
    d["macd_signal"] = d.macd.ewm(span=9, adjust=False, min_periods=9).mean()
    d["macd_hist"] = d.macd - d.macd_signal

    fc = c.shift()
    tr = pd.concat([h - l, (h - fc).abs(), (l - fc).abs()], axis=1).max(axis=1)
    d["atr"] = wilder(tr, 14)
    opp, ned = h.diff(), -l.diff()
    pdm = pd.Series(np.where((opp > ned) & (opp > 0), opp, 0.0), index=d.index)
    mdm = pd.Series(np.where((ned > opp) & (ned > 0), ned, 0.0), index=d.index)
    d["di_pluss"] = 100 * wilder(pdm, 14) / d.atr.replace(0, np.nan)
    d["di_minus"] = 100 * wilder(mdm, 14) / d.atr.replace(0, np.nan)
    d["adx"] = wilder(100 * (d.di_pluss - d.di_minus).abs() / (d.di_pluss + d.di_minus).replace(0, np.nan), 14)

    def midt(n):
        return (h.rolling(n).max() + l.rolling(n).min()) / 2

    d["tenkan"], d["kijun"] = midt(9), midt(26)
    d["sky_a"] = ((d.tenkan + d.kijun) / 2).shift(26)
    d["sky_b"] = midt(52).shift(26)

    d["volum_snitt"] = v.rolling(20).mean()
    d["volum_x"] = v / v.shift().rolling(20).mean().replace(0, np.nan)
    d["omsetning"] = (v * c).rolling(20).median()

    for k, a in demark(c.to_numpy(), h.to_numpy(), l.to_numpy()).items():
        d[k] = a
    return d
