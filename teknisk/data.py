"""Markeder og kursdata fra Yahoo Finance."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import streamlit as st
import yfinance as yf
from curl_cffi import requests

import data_sources as kilder
from signaler import analyser

MARKEDER = {
    "Oslo Børs": ("NOK", None),
    "Stockholm": ("SEK", kilder.get_stockholm_tickers),
    "Frankfurt": ("EUR", kilder.get_frankfurt_tickers),
    "Paris": ("EUR", kilder.get_paris_tickers),
    "London": ("GBp", kilder.get_london_tickers),
    "Nasdaq 100": ("USD", kilder.get_nasdaq_tickers),
    "S&P 500": ("USD", kilder.get_sp500_tickers),
}
UKE = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def oslo_liste() -> dict:
    """Ticker -> navn. Fersk liste fra Euronext, med innebygd liste som reserve."""
    fil = pd.read_csv(Path(__file__).with_name("oslo_aksjer.csv"))
    navn = dict(zip(fil.Ticker, fil.Navn))
    fersk = kilder.get_oslo_name_map()
    return {**{t: navn[t] for t in navn if t in fersk}, **fersk} if fersk else navn


def tickere(marked: str) -> dict:
    if marked == "Oslo Børs":
        return oslo_liste()
    return {t.replace(".", "-") if marked == "S&P 500" else t: "" for t in dict.fromkeys(MARKEDER[marked][1]())}


def rens(df: pd.DataFrame) -> pd.DataFrame:
    d = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    d = d[d.Close > 0].copy()
    d.index = pd.DatetimeIndex(d.index).tz_localize(None).normalize()
    d = d[~d.index.duplicated(keep="last")].sort_index()
    # Enkeltkurser som hopper mer enn 5x og rett tilbake er feil hos datakilden
    f, e = d.Close.shift(), d.Close.shift(-1)
    feil = ((d.Close > 5 * f) & (d.Close > 5 * e)) | ((d.Close < f / 5) & (d.Close < e / 5))
    d = d[~feil]
    for k in ("Open", "High", "Low"):
        d[k] = d[k].where(d[k] > 0).fillna(d.Close)
    d["High"] = d[["Open", "High", "Low", "Close"]].max(axis=1)
    d["Low"] = d[["Open", "High", "Low", "Close"]].min(axis=1)
    d["Volume"] = d.Volume.fillna(0)
    return d


def til_uke(d: pd.DataFrame) -> pd.DataFrame:
    u = d.resample("W-FRI").agg(UKE).dropna(subset=["Close"])
    u.index = u.index - pd.Timedelta(days=4)        # merkes med mandagen i uken
    return u


def _hent_en(ticker, aar):
    """Direkte oppslag mot Yahoo. Raskt, men kan bli avvist; da brukes yfinance."""
    naa = int(time.time())
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(ticker)}"
    try:
        r = requests.get(url, params=dict(period1=naa - int(aar * 365.25 * 86400), period2=naa + 86400, interval="1d"),
                         impersonate="chrome", timeout=15)
        x = r.json()["chart"]["result"][0]
        k = x["indicators"]["quote"][0]
        tid = pd.to_datetime(pd.Series(x["timestamp"]) + x["meta"].get("gmtoffset", 0), unit="s")
        d = pd.DataFrame({n: k[n.lower()] for n in ("Open", "High", "Low", "Close", "Volume")},
                         index=pd.DatetimeIndex(tid), dtype=float)
        return ticker, rens(d)
    except Exception:
        return ticker, None


def _hent_yfinance(liste, aar):
    ut = {}
    try:
        # auto_adjust=False: splittjustert, men ikke utbyttejustert. Da stemmer
        # nivåene i grafen med kursene du ser hos megleren.
        raa = yf.download(liste, period=f"{aar}y", group_by="ticker", auto_adjust=False,
                          threads=4, progress=False, timeout=20)
    except Exception:
        return ut
    if raa is None or raa.empty:
        return ut
    for t in liste:
        try:
            d = rens(raa[t] if isinstance(raa.columns, pd.MultiIndex) else raa)
            if len(d):
                ut[t] = d
        except Exception:
            continue
    return ut


@st.cache_resource(show_spinner=False)
def _minne():
    return {}, threading.Lock()


def hent_marked(marked: str, egne: tuple, uke: bool, meld=lambda andel, tekst: None) -> dict:
    """Data og signaler for et marked. Deles mellom visninger og holdes i én time."""
    minne, laas = _minne()
    nokkel = (marked, egne, uke)
    with laas:                      # to samtidige visninger skal ikke laste ned det samme
        if nokkel in minne and time.time() - minne[nokkel][0] < 3600:
            return minne[nokkel][1]
        pakke = _last_ned(marked, egne, uke, meld)
        if pakke["res"]:
            minne[nokkel] = (time.time(), pakke)
            while len(minne) > 4:   # begrenset minne på Streamlit Cloud
                minne.pop(min(minne, key=lambda k: minne[k][0]))
        return pakke


def glem(marked, egne):
    minne, _ = _minne()
    for uke in (False, True):
        minne.pop((marked, egne, uke), None)


def _last_ned(marked, egne, uke, _meld):
    navn = {t: (oslo_liste().get(t, "") if t.endswith(".OL") else "") for t in egne} if egne else tickere(marked)
    alle, data = list(navn), {}
    aar = 10 if uke else 3
    with ThreadPoolExecutor(6) as pool:
        for i, (t, d) in enumerate(pool.map(lambda t: _hent_en(t, aar), alle)):
            if d is not None and len(d):
                data[t] = d
            if i % 10 == 0:
                _meld(0.7 * i / len(alle), f"Henter kurser … {i} av {len(alle)}")
    mangler = [t for t in alle if t not in data]
    for i in range(0, len(mangler), 40):
        _meld(0.7, f"Prøver på nytt … {i} av {len(mangler)}")
        data.update(_hent_yfinance(mangler[i:i + 40], aar))

    nyeste = max((d.index[-1] for d in data.values()), default=None)
    res, kort, gamle, feilet = {}, [], [], []
    for i, (t, d) in enumerate(data.items()):
        if i % 20 == 0:
            _meld(0.7 + 0.3 * i / len(data), "Regner ut signaler …")
        if (nyeste - d.index[-1]).days > 30:
            gamle.append(t)
            continue
        try:
            r = analyser(til_uke(d) if uke else d, uke)
        except Exception:
            feilet.append(t)
            continue
        if r is None:
            kort.append(t)
        else:
            r["maal"]["dato"] = d.index[-1]
            r["navn"] = navn.get(t) or t
            res[t] = r
    return dict(res=res, nyeste=nyeste, uten_data=[t for t in alle if t not in data],
                kort=kort, gamle=gamle, feilet=feilet, hentet=pd.Timestamp.now(tz="Europe/Oslo"))
