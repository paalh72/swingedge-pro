"""Signaler: hva hver aksje har truffet på, og når det skjedde."""

import numpy as np
import pandas as pd

from formasjoner import finn_formasjoner, finn_nivaaer, vendepunkter
from indikatorer import beregn

# id: (navn, gruppe, retning)   retning: 1 = opp, -1 = ned, 0 = nøytral
SIGNALER = {
    "rsi_lav": ("RSI oversolgt", "Momentum", 1),
    "rsi_hoy": ("RSI overkjøpt", "Momentum", -1),
    "div_opp": ("Positiv RSI-divergens", "Momentum", 1),
    "div_ned": ("Negativ RSI-divergens", "Momentum", -1),
    "stoch_opp": ("Stokastisk RSI snur opp", "Momentum", 1),
    "stoch_ned": ("Stokastisk RSI snur ned", "Momentum", -1),
    "macd_opp": ("MACD krysser opp", "Momentum", 1),
    "macd_ned": ("MACD krysser ned", "Momentum", -1),
    "golden": ("Golden cross (50 over 200)", "Trend", 1),
    "death": ("Death cross (50 under 200)", "Trend", -1),
    "sma200_opp": ("Kurs krysser over SMA200", "Trend", 1),
    "sma200_ned": ("Kurs krysser under SMA200", "Trend", -1),
    "sma50_opp": ("Kurs krysser over SMA50", "Trend", 1),
    "sma50_ned": ("Kurs krysser under SMA50", "Trend", -1),
    "adx_opp": ("ADX over 25, stigende trend", "Trend", 1),
    "adx_ned": ("ADX over 25, fallende trend", "Trend", -1),
    "sky_opp": ("Brudd opp fra Ichimoku-sky", "Trend", 1),
    "sky_ned": ("Brudd ned fra Ichimoku-sky", "Trend", -1),
    "bb_under": ("Under nedre Bollinger", "Volatilitet", 1),
    "bb_over": ("Over øvre Bollinger", "Volatilitet", -1),
    "bb_trang": ("Bollinger-klem (trange bånd)", "Volatilitet", 0),
    "topp52": ("Ny 52-ukers topp", "Nivåer", 1),
    "bunn52": ("Ny 52-ukers bunn", "Nivåer", -1),
    "brudd20": ("Brudd over 20-perioders topp", "Nivåer", 1),
    "brudd55": ("Brudd over 55-perioders topp", "Nivåer", 1),
    "fall20": ("Brudd under 20-perioders bunn", "Nivåer", -1),
    "fall55": ("Brudd under 55-perioders bunn", "Nivåer", -1),
    "stotte": ("Nær støtte", "Nivåer", 1),
    "motstand": ("Nær motstand", "Nivåer", -1),
    "volum": ("Uvanlig høyt volum (over 2x)", "Volum", 0),
    "gap_opp": ("Kursgap opp (over 3 %)", "Volum", 1),
    "gap_ned": ("Kursgap ned (over 3 %)", "Volum", -1),
    "hode_skulder": ("Hode-skulder", "Formasjoner", -1),
    "hode_skulder_omvendt": ("Omvendt hode-skulder", "Formasjoner", 1),
    "dobbel_topp": ("Dobbel topp", "Formasjoner", -1),
    "dobbel_bunn": ("Dobbel bunn", "Formasjoner", 1),
    "trekant_stigende": ("Stigende trekant", "Formasjoner", 1),
    "trekant_fallende": ("Fallende trekant", "Formasjoner", -1),
    "trekant_symmetrisk": ("Symmetrisk trekant", "Formasjoner", 0),
    "td9_kjop": ("DeMark kjøps-setup 9", "DeMark", 1),
    "td9_salg": ("DeMark salgs-setup 9", "DeMark", -1),
    "td13_kjop": ("DeMark kjøps-countdown 13", "DeMark", 1),
    "td13_salg": ("DeMark salgs-countdown 13", "DeMark", -1),
}
MOTSATT = [("stoch_opp", "stoch_ned"), ("macd_opp", "macd_ned"), ("golden", "death"), ("sma200_opp", "sma200_ned"),
           ("sma50_opp", "sma50_ned"), ("sky_opp", "sky_ned"), ("adx_opp", "adx_ned"), ("brudd20", "fall20"),
           ("brudd55", "fall55"), ("gap_opp", "gap_ned"), ("div_opp", "div_ned"), ("td9_kjop", "td9_salg")]
GRUPPER = list(dict.fromkeys(v[1] for v in SIGNALER.values()))


def _kryss_opp(a, b):
    b = b if isinstance(b, pd.Series) else pd.Series(b, index=a.index)
    return (a > b) & (a.shift() <= b.shift())


def _start(betingelse):
    """Første periode i en sammenhengende tilstand."""
    b = betingelse.fillna(False).astype(bool)
    return b & ~b.shift(fill_value=False)


def _hendelser(d, uke):
    o, h, l, c = d.Open, d.High, d.Low, d.Close
    aar = 52 if uke else 252
    fh, fl = h.shift(), l.shift()
    topp = d[["sky_a", "sky_b"]].max(axis=1, skipna=False)
    bunn = d[["sky_a", "sky_b"]].min(axis=1, skipna=False)
    klem = d.bb_bredde <= d.bb_bredde.rolling(126, min_periods=100).quantile(0.05)
    volum_ok = d.volum_snitt > 0
    return {
        "stoch_opp": _kryss_opp(d.stoch_k, d.stoch_d) & (d.stoch_k.shift() < 20),
        "stoch_ned": _kryss_opp(d.stoch_d, d.stoch_k) & (d.stoch_k.shift() > 80),
        "macd_opp": _kryss_opp(d.macd, d.macd_signal),
        "macd_ned": _kryss_opp(d.macd_signal, d.macd),
        "golden": _kryss_opp(d.sma50, d.sma200),
        "death": _kryss_opp(d.sma200, d.sma50),
        "sma200_opp": _kryss_opp(c, d.sma200),
        "sma200_ned": _kryss_opp(d.sma200, c),
        "sma50_opp": _kryss_opp(c, d.sma50),
        "sma50_ned": _kryss_opp(d.sma50, c),
        "adx_opp": _kryss_opp(d.adx, 25.0) & (d.di_pluss > d.di_minus),
        "adx_ned": _kryss_opp(d.adx, 25.0) & (d.di_pluss < d.di_minus),
        "sky_opp": _kryss_opp(c, topp),
        "sky_ned": _kryss_opp(bunn, c),
        "bb_trang": _start(klem),
        "topp52": h > fh.rolling(aar).max(),
        "bunn52": l < fl.rolling(aar).min(),
        "brudd20": _start(c > fh.rolling(20).max()),
        "brudd55": _start(c > fh.rolling(55).max()),
        "fall20": _start(c < fl.rolling(20).min()),
        "fall55": _start(c < fl.rolling(55).min()),
        "volum": (d.volum_x > 2) & volum_ok,
        "gap_opp": (l > fh) & (o / c.shift() > 1.03) & volum_ok,
        "gap_ned": (h < fl) & (o / c.shift() < 0.97) & volum_ok,
        "td9_kjop": d.kjop_setup == 9,
        "td9_salg": d.salg_setup == 9,
        "td13_kjop": d.kjop_cd == 13,
        "td13_salg": d.salg_cd == 13,
    }


def _divergens(d):
    """Lavere bunn i kursen, men høyere bunn i RSI (og speilvendt for topper)."""
    h, l, c, atr, r = (d[k].to_numpy(float) for k in ("High", "Low", "Close", "atr", "rsi"))
    p = vendepunkter(h, l, c, atr, 2.0)
    ut = {}
    for navn, typ in (("div_opp", -1), ("div_ned", 1)):
        q = [x for x in p if x[2] == typ][-2:]
        if len(q) < 2 or not 5 <= q[1][0] - q[0][0] <= 60:
            continue
        a, b = q
        ra, rb = r[a[0]], r[b[0]]
        if typ == -1 and b[1] < a[1] and rb > ra + 3 and ra < 40:
            ut[navn] = b[3]
        if typ == 1 and b[1] > a[1] and rb < ra - 3 and ra > 60:
            ut[navn] = b[3]
    return ut


def analyser(df, uke=False, behold=750):
    """Full analyse av én aksje. Returnerer None hvis historikken er for kort."""
    if len(df) < 60:
        return None
    d = beregn(df)
    n = len(d)
    treff = {}
    for navn, serie in _hendelser(d, uke).items():
        pos = np.flatnonzero(serie.fillna(False).to_numpy(bool))
        if len(pos):
            treff[navn] = dict(alder=int(n - 1 - pos[-1]))
    for navn, i in _divergens(d).items():
        treff[navn] = dict(alder=int(n - 1 - i))

    # Tilstander som gjelder nå. Alder = hvor lenge tilstanden har vart.
    c = float(d.Close.iloc[-1])
    for navn, b in (("bb_under", d.Close < d.bb_nedre), ("bb_over", d.Close > d.bb_ovre)):
        if bool(b.iloc[-1]):
            treff[navn] = dict(alder=_varighet(b))

    nivaaer = finn_nivaaer(d)
    for x in nivaaer:
        avstand = c / x["nivaa"] - 1
        if 0 <= avstand <= 0.015:
            treff.setdefault("stotte", dict(alder=0, nivaa=x["nivaa"]))
        elif -0.015 <= avstand < 0:
            treff.setdefault("motstand", dict(alder=0, nivaa=x["nivaa"]))

    former = finn_formasjoner(d)
    for f in former:
        treff[f["type"]] = dict(alder=int(n - 1 - f["indeks"]), status=f["status"],
                                kvalitet=f["kvalitet"], retning=f["retning"])
        dato = d.index
        f["punkter"] = [(dato[i], float(y)) for i, y in f["punkter"]]
        f["linjer"] = [[(dato[i], float(y)) for i, y in q] for q in f["linjer"]]
        f["merker"] = [(dato[i], float(y), t) for i, y, t in f["merker"]]

    aar = 52 if uke else 252
    siste = d.iloc[-1]
    ukevolum = 5 if uke else 1
    maal = dict(
        kurs=c, dato=d.index[-1],
        endring=(c / float(d.Close.iloc[-2]) - 1) * 100,
        rsi=siste.rsi, bb_pst=siste.bb_pst, adx=siste.adx, volum_x=siste.volum_x,
        sma50=(c / siste.sma50 - 1) * 100, sma200=(c / siste.sma200 - 1) * 100,
        fra_topp=(c / d.High.tail(aar).max() - 1) * 100,
        omsetning=siste.omsetning / ukevolum / 1e6, atr=siste.atr,
        illikvid=bool((df.Volume.tail(20) == 0).sum() >= 3),
    )
    d = d.tail(behold)
    d = d.astype({k: "float32" for k in d.columns if d[k].dtype == "float64" and k not in ("Open", "High", "Low", "Close", "Volume")})
    return dict(df=d, treff=treff, maal=maal, nivaaer=nivaaer, formasjoner=former)


def _varighet(b):
    a = b.fillna(False).to_numpy(bool)[::-1]
    return int(np.argmin(a)) - 1 if not a.all() else len(a) - 1


def treff_for(res, rsi_lav=30, rsi_hoy=70, maks_alder=5):
    """Aktive signaler med brukerens RSI-grenser. Liste sortert med ferskest først."""
    r = res["df"].rsi
    alle = dict(res["treff"])
    if r.iloc[-1] < rsi_lav:
        alle["rsi_lav"] = dict(alder=_varighet(r < rsi_lav), naa=True)
    if r.iloc[-1] > rsi_hoy:
        alle["rsi_hoy"] = dict(alder=_varighet(r > rsi_hoy), naa=True)
    # Et nyere signal motsatt vei gjør det eldre utdatert
    for a, b in MOTSATT:
        if a in alle and b in alle and alle[a]["alder"] != alle[b]["alder"]:
            alle.pop(a if alle[a]["alder"] > alle[b]["alder"] else b)
    ut = []
    for k, x in alle.items():
        tilstand = k in ("rsi_lav", "rsi_hoy", "bb_under", "bb_over")   # gjelder i dag uansett varighet
        if tilstand or x["alder"] <= maks_alder or x.get("status") == "under dannelse":
            ut.append(dict(id=k, navn=SIGNALER[k][0], gruppe=SIGNALER[k][1],
                           retning=x.get("retning", SIGNALER[k][2]), **{i: v for i, v in x.items() if i != "retning"}))
    return sorted(ut, key=lambda x: x["alder"])
