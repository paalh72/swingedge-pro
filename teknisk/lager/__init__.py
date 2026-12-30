"""Watchlist og lagrede filtre. Ligger i nettleseren din, så ingen database trengs."""

import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

_lager = components.declare_component("teknisk_lager", path=str(Path(__file__).parent / "frontend"))
STANDARD = {"watchlist": [], "filtre": {}}


def data():
    return st.session_state.setdefault("lager", json.loads(json.dumps(STANDARD)))


def endret():
    """Kalles etter hver endring, slik at nettleseren lagrer den."""
    st.session_state.lager_nr = st.session_state.get("lager_nr", 0) + 1


def koble_til():
    """Må tegnes i hver kjøring. Leser lagrede data første gang og skriver endringer."""
    nr = st.session_state.get("lager_nr", 0)
    svar = _lager(nr=nr, data=json.dumps(data()) if nr else None, key="lager_komp", default=None)
    if svar and svar.get("id") != st.session_state.get("lager_id"):
        st.session_state.lager_id = svar["id"]
        # Første lesing skal ikke overskrive noe brukeren alt har rukket å endre
        if svar.get("data") and (svar["id"] != 1 or nr == 0):
            try:
                x = json.loads(svar["data"])
                st.session_state.lager = {"watchlist": [str(t) for t in x.get("watchlist", [])],
                                          "filtre": dict(x.get("filtre", {}))}
                st.rerun()
            except (ValueError, TypeError, AttributeError):
                pass
