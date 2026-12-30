"""Teknisk analyse: velg marked, filtrer på signaler, tegn i grafen."""

import pandas as pd
import streamlit as st

import lager
from data import MARKEDER, glem, hent_marked
from graf import vis_graf
from signaler import SIGNALER, treff_for

st.set_page_config(page_title="Teknisk analyse", page_icon="📈", layout="wide")

STD = dict(f_signaler=[], f_krav="Minst ett", f_retning="Alle", f_alder=3, f_rsi=(0, 100), f_lav=30, f_hoy=70,
           f_oms=0.0, f_illikvid=False, f_alle=False, f_adx=0, f_volum=0.0, f_sma="Alle", f_kvalitet=0)
FORM = [k for k, v in SIGNALER.items() if v[1] == "Formasjoner"]
FERDIGE = {
    "Alle signaler": {},
    "RSI under 30": dict(f_rsi=(0, 30)),
    "RSI under 20": dict(f_rsi=(0, 20)),
    "RSI under 35 og under nedre Bollinger": dict(f_rsi=(0, 35), f_signaler=["bb_under"]),
    "RSI over 70": dict(f_rsi=(70, 100)),
    "Hode-skulder, begge veier": dict(f_signaler=["hode_skulder", "hode_skulder_omvendt"], f_alder=10),
    "Alle formasjoner": dict(f_signaler=FORM, f_alder=10),
    "Utbrudd med høyt volum": dict(f_signaler=["brudd20", "brudd55", "topp52"], f_volum=1.5),
    "Golden og death cross": dict(f_signaler=["golden", "death"], f_alder=20),
    "DeMark 9 og 13": dict(f_signaler=[k for k, v in SIGNALER.items() if v[1] == "DeMark"]),
    "RSI-divergens": dict(f_signaler=["div_opp", "div_ned"], f_alder=10),
}
PIL = {1: "▲", -1: "▼", 0: "◆"}


def passord_ok():
    """Samme passord som i SwingEdge Pro. Uten passord i secrets er appen åpen (lokal bruk)."""
    try:
        fasit = st.secrets["general"]["password"]
    except Exception:
        return True
    if st.session_state.get("inne"):
        return True
    svar = st.text_input("Passord", type="password")
    if svar and svar == fasit:
        st.session_state.inne = True
        st.rerun()
    if svar:
        st.error("Feil passord. Prøv igjen.")
    return False


def bruk_filter(verdier):
    for k, v in {**STD, **verdier}.items():
        st.session_state[k] = tuple(v) if k == "f_rsi" else (list(v) if isinstance(v, list) else v)


def tall(x, d=2):
    return "–" if x is None or pd.isna(x) else f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def alder_tekst(n, uke):
    if uke:
        return "denne uken" if n == 0 else f"{n} uke{'r' if n > 1 else ''} siden"
    return "siste dag" if n == 0 else f"{n} børsdag{'er' if n > 1 else ''} siden"


def hent(marked, egne, uke):
    bar = st.empty()
    try:
        return hent_marked(marked, egne, uke,
                           meld=lambda a, t: bar.progress(min(max(a, 0.0), 1.0), text=t))
    finally:
        bar.empty()


# ---------------------------------------------------------------- filter
def filterpanel():
    lagrede = lager.data()["filtre"]
    valg = list(FERDIGE) + [f"★ {n}" for n in lagrede]

    def velg():
        n = st.session_state.f_ferdig
        if n:
            bruk_filter(lagrede.get(n[2:], {}) if n.startswith("★ ") else FERDIGE[n])

    a, b, c = st.columns([2, 4, 1.3], vertical_alignment="bottom")
    a.selectbox("Ferdige filtre", valg, key="f_ferdig", on_change=velg)
    b.multiselect("Signaler", list(SIGNALER), key="f_signaler", placeholder="Alle signaler",
                  format_func=lambda k: f"{SIGNALER[k][1]}: {SIGNALER[k][0]}")
    c.radio("Treff på", ["Minst ett", "Alle valgte"], key="f_krav")

    a, b, c, d = st.columns([2.2, 2.2, 1.6, 1.4], vertical_alignment="bottom")
    a.slider("RSI mellom", 0, 100, key="f_rsi")
    b.slider("Signalet er høyst så gammelt (perioder)", 0, 20, key="f_alder",
             help="0 er bare siste dag (eller uke). Gjelder ikke tilstander som varer, som RSI og Bollinger, eller formasjoner under dannelse.")
    c.selectbox("Retning", ["Alle", "Opp ▲", "Ned ▼"], key="f_retning")
    d.toggle("Vis alle aksjer", key="f_alle", help="Viser hele markedet og ser bort fra filtrene.")

    with st.expander("Flere filtre og lagring"):
        a, b, c, d = st.columns(4)
        a.number_input("RSI oversolgt under", 1, 50, key="f_lav")
        a.number_input("RSI overkjøpt over", 50, 99, key="f_hoy")
        b.number_input("Minste omsetning per dag (mill.)", 0.0, 10000.0, step=1.0, key="f_oms", help="Median siste 20 perioder, i lokal valuta.")
        b.checkbox("Skjul illikvide aksjer", key="f_illikvid", help="Aksjer uten handel i minst 3 av de siste 20 periodene.")
        c.number_input("Minste volum mot snittet", 0.0, 20.0, step=0.5, key="f_volum")
        c.number_input("Minste ADX", 0, 60, key="f_adx")
        d.selectbox("Mot 200-snittet", ["Alle", "Over", "Under"], key="f_sma")
        d.slider("Minste kvalitet på formasjoner", 0, 100, key="f_kvalitet")
        a, b, c = st.columns([3, 1, 1], vertical_alignment="bottom")
        navn = a.text_input("Lagre dette filteret som", placeholder="For eksempel: Min bunnliste").strip()
        if b.button("Lagre", disabled=not navn, width="stretch"):
            lagrede[navn] = {k: st.session_state[k] for k in STD}
            lager.endret()
            st.toast(f"Filteret «{navn}» er lagret.")
            st.rerun()
        valgt = st.session_state.f_ferdig or ""
        if valgt.startswith("★ ") and c.button("Slett valgt", width="stretch"):
            lagrede.pop(valgt[2:], None)
            del st.session_state["f_ferdig"]
            lager.endret()
            st.rerun()


def passer(m, treff):
    s = st.session_state
    lav, hoy = s.f_rsi
    if (lav, hoy) != (0, 100) and not (pd.notna(m["rsi"]) and lav <= m["rsi"] <= hoy):
        return []
    if s.f_illikvid and m["illikvid"] or (s.f_oms and not m["omsetning"] >= s.f_oms):
        return []
    if s.f_volum and not m["volum_x"] >= s.f_volum or (s.f_adx and not m["adx"] >= s.f_adx):
        return []
    if s.f_sma != "Alle" and (pd.isna(m["sma200"]) or (m["sma200"] > 0) != (s.f_sma == "Over")):
        return []
    r = {"Opp ▲": 1, "Ned ▼": -1}.get(s.f_retning)
    treff = [t for t in treff if (r is None or t["retning"] == r) and t.get("kvalitet", 100) >= s.f_kvalitet]
    if s.f_signaler:
        ids = {t["id"] for t in treff}
        if s.f_krav == "Alle valgte" and not set(s.f_signaler) <= ids:
            return []
        treff = [t for t in treff if t["id"] in s.f_signaler]
    return treff


# ---------------------------------------------------------------- liste og graf
def signaltekst(t):
    x = f"{PIL[t['retning']]} {t['navn']}"
    return x + (" (dannes)" if t.get("status") == "under dannelse" else "")


def liste_og_graf(pakke, uke, valuta, filtrer, nokkel):
    s, rader = st.session_state, []
    for t, r in pakke["res"].items():
        alle = treff_for(r, s.f_lav if filtrer else 30, s.f_hoy if filtrer else 70, s.f_alder if filtrer else 5)
        vis = passer(r["maal"], alle) if filtrer and not s.f_alle else alle
        if filtrer and not s.f_alle and not vis:
            # RSI-området er et filter i seg selv: treff der vises selv uten andre signaler
            if not (tuple(s.f_rsi) != (0, 100) and not s.f_signaler and s.f_retning == "Alle" and _bare_tall(r["maal"])):
                continue
        m = r["maal"]
        rader.append({
            "Ticker": t, "Navn": r["navn"], "Kurs": m["kurs"], "Endring": m["endring"], "RSI": m["rsi"],
            "Signaler": ", ".join(signaltekst(x) for x in vis[:4]) + (f" +{len(vis) - 4}" if len(vis) > 4 else ""),
            "Antall": len(vis), "Sist": vis[0]["alder"] if vis else None, "Volum": m["volum_x"],
            "Mot SMA200": m["sma200"], "Fra topp": m["fra_topp"], "Oms.": m["omsetning"],
            "Merknad": "Illikvid" if m["illikvid"] else ("Gammel kurs" if (pakke["nyeste"] - m["dato"]).days > 4 else ""),
        })
    if not rader:
        st.info("Ingen aksjer passer filteret akkurat nå. Utvid RSI-området, øk alderen på signalet eller velg færre signaler.")
        return
    tab = pd.DataFrame(rader)
    if filtrer and tuple(s.f_rsi) != (0, 100) and not s.f_alle:
        tab = tab.sort_values("RSI", ascending=s.f_rsi[0] == 0)
    else:
        tab = tab.assign(_i=tab.Merknad.eq("Illikvid")).sort_values(["_i", "Sist", "Antall"], ascending=[True, True, False],
                                                                    na_position="last").drop(columns="_i")
    tab = tab.reset_index(drop=True)
    tickere = tab.Ticker.tolist()
    st.markdown(f"**{len(tab)} av {len(pakke['res'])} aksjer.** Klikk på en rad for å åpne grafen, eller på en overskrift for å sortere.")

    n = st.column_config.NumberColumn
    hend = st.dataframe(
        tab, hide_index=True, width="stretch", height=min(420, 38 + 35 * len(tab)),
        on_select="rerun", selection_mode="single-cell", key=f"tabell_{nokkel}",
        column_config={
            "Navn": st.column_config.TextColumn(width="medium"), "Signaler": st.column_config.TextColumn(width="large"),
            "Kurs": n(f"Kurs ({valuta})" if valuta else "Kurs", format="%.2f"), "Endring": n("Endring %", format="%+.1f"),
            "RSI": n(format="%.0f"), "Sist": n("Alder", format="%d", help="Perioder siden ferskeste signal"),
            "Volum": n("Volum x", format="%.1f", help="Siste volum mot snittet av de 20 foregående"),
            "Mot SMA200": n("Mot SMA200 %", format="%+.0f"), "Fra topp": n("Fra 52u-topp %", format="%.0f"),
            "Oms.": n("Oms. mill./dag", format="%.1f"),
        })
    celler = [tuple(x) for x in hend.selection.cells]
    if celler and s.get(f"sist_{nokkel}") != (celler, tickere):
        s[f"sist_{nokkel}"] = (celler, tickere)
        if celler[0][0] < len(tickere):
            s[f"valgt_{nokkel}"] = tickere[celler[0][0]]
    vk = f"valgt_{nokkel}"
    if s.get(vk) not in tickere:
        s[vk] = tickere[0]

    def bla(d):
        s[vk] = tickere[(tickere.index(s[vk]) + d) % len(tickere)]

    a, b, c, d = st.columns([4, 1, 1, 1.6], vertical_alignment="bottom")
    a.selectbox("Aksje i grafen", tickere, key=vk, format_func=lambda t: f"{t}  {pakke['res'][t]['navn']}")
    b.button("← Forrige", on_click=bla, args=(-1,), width="stretch", key=f"f_{nokkel}")
    c.button("Neste →", on_click=bla, args=(1,), width="stretch", key=f"n_{nokkel}")
    t = s[vk]
    liste = lager.data()["watchlist"]
    if d.button("Fjern fra watchlist" if t in liste else "Legg i watchlist", width="stretch", key=f"w_{nokkel}"):
        liste.remove(t) if t in liste else liste.append(t)
        lager.endret()
        st.rerun()

    r = pakke["res"][t]
    m = r["maal"]
    aktive = treff_for(r, s.f_lav, s.f_hoy, max(s.f_alder, 5))
    st.markdown(f"#### {r['navn']} ({t})")
    st.caption(f"{tall(m['kurs'])} {valuta} ({tall(m['endring'], 1)} %), RSI {tall(m['rsi'], 0)}, ADX {tall(m['adx'], 0)}. "
               f"Siste kurs {m['dato']:%d.%m.%Y}." + (" Lite handlet: signalene er mindre pålitelige." if m["illikvid"] else ""))
    synlige = {x["id"] for x in aktive if x["gruppe"] == "Formasjoner"}
    vis_graf(t, r, uke, synlige)

    a, b = st.columns([3, 2])
    with a:
        st.markdown("**Aktive signaler**")
        if not aktive:
            st.write("Ingen signaler akkurat nå.")
        form = {f["type"]: f for f in r["formasjoner"]}
        punkter = []
        for x in aktive:
            tekst = f"{PIL[x['retning']]} **{x['navn']}**, "
            if x["id"] in ("rsi_lav", "rsi_hoy", "bb_under", "bb_over"):
                tekst += f"har vart i {x['alder'] + 1} {'uke' if uke else 'børsdag'}{'' if x['alder'] == 0 else ('r' if uke else 'er')}"
            elif x["id"] in ("stotte", "motstand"):
                tekst += f"nivå {tall(x['nivaa'])}"
            elif x["id"] in form:
                f = form[x["id"]]
                tekst += f"{f['status']}, kvalitet {f['kvalitet']} av 100, bruddnivå {tall(f['nivaa'])}"
                tekst += f", teoretisk mål {tall(f['maal'])}" if f["maal"] else ""
            else:
                tekst += alder_tekst(x["alder"], uke)
            punkter.append(tekst)
        st.markdown("  \n".join(punkter))
    with b, st.expander("Posisjonsstørrelse"):
        x, y = st.columns(2)
        kapital = x.number_input("Portefølje", 1000, 1_000_000_000, 100_000, step=10_000, key="p_kap")
        risiko = y.number_input("Risiko per handel (%)", 0.1, 10.0, 1.0, step=0.1, key="p_ris")
        inn = x.number_input("Kjøpskurs", 0.0, value=float(round(m["kurs"], 4)), key=f"p_inn_{t}_{uke}")
        stopp = y.number_input("Stopp", 0.0, value=float(round(max(m["kurs"] - 2 * m["atr"], 0), 4)), key=f"p_st_{t}_{uke}",
                               help="Forslaget er 2 x ATR under kursen.")
        kjop = inn / 100 if valuta == "GBp" else inn
        tap = (inn - stopp) / 100 if valuta == "GBp" else inn - stopp
        if tap <= 0 or inn <= 0:
            st.warning("Stoppen må ligge under kjøpskursen.")
        else:
            antall = int(min(kapital * risiko / 100 / tap, kapital / kjop))
            st.write(f"**{antall:,} aksjer**, verdi {tall(antall * kjop, 0)}. Tap ved stopp: {tall(antall * tap, 0)}.".replace(",", " ", 1) if antall >= 1000
                     else f"**{antall} aksjer**, verdi {tall(antall * kjop, 0)}. Tap ved stopp: {tall(antall * tap, 0)}.")
            st.caption("Porteføljen må oppgis i aksjens valuta. Tapet kan bli større hvis kursen åpner under stoppen.")


def _bare_tall(m):
    """Oppfyller aksjen tallfiltrene, uavhengig av signaler?"""
    return bool(passer(m, [dict(id="_", retning=0)]))


# ---------------------------------------------------------------- app
if not passord_ok():
    st.stop()
for k, v in STD.items():
    st.session_state.setdefault(k, v)
    st.session_state[k] = st.session_state[k]      # beholdes når man bytter side

SIDER = ["Finn aksjer", "Watchlist", "Børsmeldinger", "Rapportreaksjon"]
with st.sidebar:
    st.title("Teknisk analyse")
    side = st.radio("Side", SIDER, label_visibility="collapsed")
    st.divider()
    marked = st.selectbox("Marked", list(MARKEDER) + ["Egen liste"], key="marked")
    egne = ()
    if marked == "Egen liste":
        tekst = st.text_area("Tickere fra Yahoo Finance", "EQNR.OL, LINK.OL, AUTO.OL, NVDA", key="egne")
        egne = tuple(dict.fromkeys(x.strip().upper() for x in tekst.replace("\n", ",").replace(";", ",").split(",") if x.strip()))
    uke = st.radio("Tidsramme", ["Dag", "Uke"], horizontal=True, key="tf") == "Uke"
    if st.button("Hent data", type="primary", width="stretch"):
        st.session_state.hentet = (marked, egne)
        glem(marked, egne)

klar = st.session_state.get("hentet")
pakke = None
if side == "Finn aksjer":
    if not klar or klar != (marked, egne):
        st.subheader("Velg marked og trykk «Hent data»")
        st.write("Alle aksjene i markedet lastes ned og sjekkes for signaler. Oslo Børs tar rundt et halvt minutt.")
    elif egne == () and marked == "Egen liste":
        st.warning("Skriv inn minst én ticker, for eksempel EQNR.OL.")
    else:
        pakke = hent(marked, egne, uke)
        if not pakke["res"]:
            st.error("Fikk ingen kurser fra Yahoo Finance. Vent et par minutter og trykk «Hent data» på nytt.")
        else:
            filterpanel()
            liste_og_graf(pakke, uke, MARKEDER.get(marked, ("",))[0], True, "finn")
elif side == "Watchlist":
    st.subheader("Watchlist")
    wl = lager.data()["watchlist"]
    a, b = st.columns([4, 1], vertical_alignment="bottom")
    ny = a.text_input("Legg til ticker", placeholder="DNB.OL", key="ny_ticker").strip().upper()
    if b.button("Legg til", disabled=not ny, width="stretch") and ny not in wl:
        wl.append(ny)
        lager.endret()
        st.rerun()
    if not wl:
        st.info("Listen er tom. Legg til en ticker her, eller trykk «Legg i watchlist» under en graf.")
    else:
        pakke = hent("Watchlist", tuple(wl), uke)
        if pakke["res"]:
            liste_og_graf(pakke, uke, "", False, "wl")
        mangler = [t for t in wl if t not in pakke["res"]]
        if mangler:
            st.warning("Fant ikke nok kurser for: " + ", ".join(mangler))
            if st.button("Fjern disse fra listen"):
                wl[:] = [t for t in wl if t not in mangler]
                lager.endret()
                st.rerun()
elif side == "Børsmeldinger":
    from newsweb import render_newsweb
    render_newsweb(lager.data()["watchlist"] or None)
else:
    from earnings_reaction import render_earnings_reaction_tab
    st.session_state["watchlist"] = lager.data()["watchlist"]
    render_earnings_reaction_tab()

with st.sidebar:
    if pakke and pakke["res"]:
        st.caption(f"{len(pakke['res'])} aksjer, hentet kl. {pakke['hentet']:%H:%M}. Nyeste kurs {pakke['nyeste']:%d.%m.%Y}. "
                   "Yahoo Finance, kan være forsinket.")
        utelatt = {"Ingen kurser hos Yahoo": pakke["uten_data"], "For kort historikk": pakke["kort"],
                   "Ikke handlet siste 30 dager": pakke["gamle"], "Beregningen feilet": pakke["feilet"]}
        if any(utelatt.values()):
            with st.expander(f"Utelatte aksjer ({sum(map(len, utelatt.values()))})"):
                for k, v in utelatt.items():
                    if v:
                        st.write(f"**{k}:** " + ", ".join(v))
    st.divider()
    st.caption("Watchlist, filtre og tegninger lagres i denne nettleseren.")
    lager.koble_til()
    st.caption("Signalene er hjelp til å finne aksjer, ikke kjøps- eller salgsråd.")
