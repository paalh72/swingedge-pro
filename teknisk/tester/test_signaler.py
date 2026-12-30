"""Kjør: python tester/test_signaler.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indikatorer import beregn, demark, rsi
from formasjoner import finn_formasjoner, vendepunkter
from signaler import analyser, treff_for, _hendelser


def serie(knekk, per=12, stoy=0.0, start=60):
    """Kurs som går i rette linjer mellom knekkpunkter, etter en rolig opptakt."""
    x = np.arange(len(knekk)) * per
    c = np.interp(np.arange(x[-1] + 1), x, knekk)
    c = np.r_[np.full(start, knekk[0]) + np.sin(np.arange(start)) * .3, c]
    if stoy: c = c + np.random.default_rng(1).normal(0, stoy, len(c))
    i = pd.bdate_range("2025-01-01", periods=len(c))
    return pd.DataFrame(dict(Open=c, High=c * 1.004, Low=c * .996, Close=c, Volume=1e5), index=i)


def typer(knekk, **k):
    return {f["type"]: f for f in finn_formasjoner(beregn(serie(knekk, **k)))}


# RSI mot en uavhengig utregning rett fra Wilders formel
g = np.random.default_rng(3); c = pd.Series(100 * np.exp(np.cumsum(g.normal(0, .02, 900))))
opp = ned = 0.0; fasit = []
for i, d in enumerate(c.diff().fillna(0)):
    opp, ned = opp + (max(d, 0) - opp) / 14, ned + (max(-d, 0) - ned) / 14
    fasit.append(100 - 100 / (1 + opp / ned) if ned else np.nan)
assert abs(rsi(c).iloc[300:].to_numpy() - np.array(fasit)[300:]).max() < 1e-6

# Formasjoner
hs = [80, 110, 100, 122, 100, 111]
f = typer(hs + [104]); assert f["hode_skulder"]["status"] == "under dannelse", f
f = typer(hs + [94]); x = f["hode_skulder"]; assert x["status"] == "bekreftet" and x["retning"] == -1
assert abs(x["nivaa"] - 100) < 1.5 and 74 < x["maal"] < 81, x
f = typer([200 - k for k in hs + [94]]); x = f["hode_skulder_omvendt"]
assert x["status"] == "bekreftet" and x["maal"] > 118, x
assert "hode_skulder" not in typer(hs + [125])                     # ny topp ugyldiggjør
assert "hode_skulder" not in typer([80, 110, 100, 111, 100, 110, 94])   # like topper er ikke hode-skulder
assert typer([80, 110, 98, 110.5, 94])["dobbel_topp"]["status"] == "bekreftet"
assert typer([120, 90, 102, 89.7, 106])["dobbel_bunn"]["status"] == "bekreftet"
assert "trekant_stigende" in typer([80, 110, 90, 110, 98, 110, 104])
assert not typer(list(np.linspace(80, 160, 8)))                    # jevn trend gir ingen formasjon

# DeMark: ni stigende dager gir én setup 9, ikke flere
n = 30; k = np.arange(n) + 100.0; dm = demark(k, k + 1, k - 1)
assert (dm["salg_setup"] == 9).sum() == 1 and dm["salg_cd"].max() == 13 and dm["kjop_setup"].max() == 0

# Ingen fremtidsinformasjon: signaler på en dato endres ikke når nye dager kommer til
d = serie(list(100 + 15 * g.normal(size=40)), per=9, stoy=1)
hele = _hendelser(beregn(d), False); kort = _hendelser(beregn(d.iloc[:300]), False)
for navn in hele:
    assert (hele[navn].iloc[:300].fillna(False) == kort[navn].fillna(False)).all(), navn

# RSI-grensen styrer listen
r = analyser(serie([150, 100], per=90))
assert any(t["id"] == "rsi_lav" for t in treff_for(r, 30)) and not any(t["id"] == "rsi_lav" for t in treff_for(r, -1))
print("Alle tester bestått")
