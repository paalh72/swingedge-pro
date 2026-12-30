#!/bin/bash
# Dobbeltklikk for å starte. Første gang tar noen minutter fordi programpakkene installeres.
cd "$(dirname "$0")" || exit 1
M="$HOME/.teknisk-analyse"
[ -x "$M/bin/python" ] || python3 -m venv "$M" || { echo "Fant ikke Python 3. Last det ned fra python.org og prøv igjen."; read -r; exit 1; }
"$M/bin/python" -m pip install -q --upgrade pip && "$M/bin/python" -m pip install -q -r requirements.txt || { echo "Installeringen feilet. Kopier teksten over og send den til Claude."; read -r; exit 1; }
"$M/bin/python" -m streamlit run app.py --browser.gatherUsageStats false
