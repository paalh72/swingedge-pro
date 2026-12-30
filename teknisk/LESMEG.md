# Teknisk analyse

Ny versjon av SwingEdge Pro. Ligger i sin egen mappe og endrer ingenting i den gamle appen (`app.py` i mappen over).

**På Mac:** dobbeltklikk `Start på Mac.command`. Sier Mac-en nei, høyreklikk filen og velg Åpne.

**På Streamlit Cloud:** legg mappen `teknisk` i GitHub-repoet, trykk Create app, velg samme repo og oppgi `teknisk/app.py` som Main file path. Kopier passordet fra den gamle appens Secrets (`[general]` og `password = "..."`). Uten passord er appen åpen for alle med lenken.

**Tilbake til gammel versjon:** bruk den gamle appen som før. Den nye fjernes ved å slette mappen `teknisk`.

| Fil | Innhold |
|---|---|
| `app.py` | Sidene, filtrene og listen |
| `data.py` | Markeder og kurser fra Yahoo Finance |
| `indikatorer.py` | RSI, Bollinger, MACD, ADX, Ichimoku, DeMark |
| `signaler.py` | Signalene og når de kom |
| `formasjoner.py` | Hode-skulder, dobbel topp/bunn, trekanter, støtte/motstand |
| `graf/` | Interaktiv graf (KLineChart, Apache 2.0) |
| `lager/` | Watchlist og filtre, lagret i nettleseren |
| `tester/` | `python tester/test_signaler.py` |
