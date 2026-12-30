"""Interaktiv kursgraf (KLineChart, Apache 2.0). Tegninger lagres i nettleseren per aksje."""

from pathlib import Path

import numpy as np
import streamlit.components.v1 as components

_graf = components.declare_component("teknisk_graf", path=str(Path(__file__).parent / "frontend"))
_FELT = ("sma20 sma50 sma200 ema9 ema21 bb_ovre bb_nedre rsi stoch_k stoch_d macd macd_signal macd_hist adx di_pluss "
         "di_minus tenkan kijun sky_a sky_b volum_snitt kjop_setup salg_setup kjop_cd salg_cd").split()


def _ms(dato):
    return int(dato.timestamp() * 1000)


def _kol(s, desimaler=4):
    a = np.round(s.to_numpy(float), desimaler)
    return [x if np.isfinite(x) else None for x in a.tolist()]


def vis_graf(ticker, res, uke, vis_former=None):
    d = res["df"]
    kol = {"tid": [_ms(t) for t in d.index]}
    kol.update({k.lower(): _kol(d[k]) for k in ("Open", "High", "Low", "Close", "Volume")})
    kol.update({k: _kol(d[k]) for k in _FELT})
    punkt = lambda t, y: dict(timestamp=_ms(t), value=round(y, 4))
    former = [dict(retning=f["retning"], under=f["type"] in ("hode_skulder_omvendt", "dobbel_bunn"),
                   punkter=[punkt(*p) for p in f["punkter"]], linjer=[[punkt(*p) for p in q] for q in f["linjer"]],
                   merker=[dict(punkt(t, y), tekst=s) for t, y, s in f["merker"]])
              for f in res["formasjoner"] if vis_former is None or f["type"] in vis_former]
    tf = "uke" if uke else "dag"
    nokkel = f"{ticker}|{tf}|{d.index[-1]}|{d.Close.iloc[-1]}|{d.Volume.iloc[-1]}|{[f['type'] for f in res['formasjoner'] if vis_former is None or f['type'] in vis_former]}"
    _graf(ticker=ticker, tf=tf, kol=kol, nivaaer=res["nivaaer"], formasjoner=former, nokkel=nokkel, key="graf", default=None)
