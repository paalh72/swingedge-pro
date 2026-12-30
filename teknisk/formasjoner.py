"""Kursformasjoner og støtte/motstand, bygget på vendepunkter i kursen (sikksakk).

Bunnformasjoner finnes ved å speile kursen og bruke samme regler som for toppene.
Alle formasjoner får kvalitet 0-100 og status «under dannelse» eller «bekreftet».
"""

import numpy as np

MAKS_ALDER = 120        # vendepunkter eldre enn dette (i perioder) starter ikke nye treff


def vendepunkter(h, l, c, atr, mult):
    """Bekreftede topper og bunner. Snuoperasjonen må være minst mult x ATR og 3 %."""
    n, ut = len(c), []
    if n < 30:
        return ut
    retning, ti, bi = 0, 0, 0
    for i in range(1, n):
        krav = max(mult * atr[i], 0.03 * abs(c[i])) if np.isfinite(atr[i]) else 0.05 * abs(c[i])
        if retning >= 0 and h[i] > h[ti]:
            ti = i
        if retning <= 0 and l[i] < l[bi]:
            bi = i
        if retning >= 0 and ti < i and h[ti] - l[i] >= krav:
            ut.append((ti, h[ti], 1, i))
            retning, bi = -1, i
        elif retning <= 0 and bi < i and h[i] - l[bi] >= krav:
            ut.append((bi, l[bi], -1, i))
            retning, ti = 1, i
    return ut


def _utfall(c, fra, linje, tak, maks_vent):
    """Følg kursen etter formasjonen. Returnerer (status, brudd-indeks) eller None hvis ugyldig."""
    n = len(c)
    for i in range(fra, n):
        if c[i] < linje(i):
            # Bekreftet. Forkastes hvis kursen senere har gått helt tilbake over toppen.
            return None if np.any(c[i:] > tak) else ("bekreftet", i)
        if c[i] > tak or i - fra > maks_vent:
            return None
    return ("under dannelse", None)


def _poeng(*avvik):
    """Snitt av avvik der 0 er perfekt og 1 er på grensen av kravet."""
    return int(round(100 - 60 * float(np.mean(np.clip(avvik, 0, 1)))))


def _hode_skulder(p, c, n):
    for k in range(1, len(p) - 4):
        f, vs, b1, hd, b2, hs = p[k - 1], p[k], p[k + 1], p[k + 2], p[k + 3], p[k + 4]
        if vs[2] != 1 or n - 1 - hs[0] > MAKS_ALDER:
            continue
        stig = (b2[1] - b1[1]) / (b2[0] - b1[0])

        def nakke(i, b1=b1, stig=stig):
            return b1[1] + stig * (i - b1[0])

        hoyde = hd[1] - nakke(hd[0])
        bredde = hs[0] - vs[0]
        if hoyde < 0.05 * abs(hd[1]) or not 15 <= bredde <= 180:
            continue
        a, b = vs[1] - nakke(vs[0]), hs[1] - nakke(hs[0])
        if not (0.25 * hoyde <= a <= 0.85 * hoyde and 0.25 * hoyde <= b <= 0.85 * hoyde):
            continue
        ulik, skjev = abs(a - b) / hoyde, abs(b2[1] - b1[1]) / hoyde
        tid = max(hd[0] - vs[0], hs[0] - hd[0]) / max(1, min(hd[0] - vs[0], hs[0] - hd[0]))
        if ulik > 0.3 or skjev > 0.4 or tid > 3:
            continue
        if f[1] > min(b1[1], b2[1]) - 0.2 * hoyde:      # krever en trend å snu
            continue
        u = _utfall(c, hs[0] + 1, nakke, hs[1] + 0.02 * abs(hs[1]), bredde)
        if u is None:
            continue
        slutt = u[1] if u[1] is not None else n - 1
        yield dict(type="hode_skulder", status=u[0], brudd=u[1], sist=hs[3],
                   kvalitet=_poeng(ulik / 0.3, skjev / 0.4, (tid - 1) / 2),
                   punkter=[(x[0], x[1]) for x in (f, vs, b1, hd, b2, hs)],
                   linjer=[[(b1[0], b1[1]), (slutt, nakke(slutt))]],
                   merker=[(vs[0], vs[1], "Skulder"), (hd[0], hd[1], "Hode"), (hs[0], hs[1], "Skulder")],
                   nivaa=nakke(slutt), maal=nakke(slutt) - hoyde)


def _dobbel_topp(p, c, n):
    for k in range(1, len(p) - 2):
        f, t1, b, t2 = p[k - 1:k + 3]
        if t1[2] != 1 or n - 1 - t2[0] > MAKS_ALDER:
            continue
        hoyde = min(t1[1], t2[1]) - b[1]
        ulik = abs(t1[1] - t2[1])
        bredde = t2[0] - t1[0]
        if hoyde < 0.06 * abs(t1[1]) or not 10 <= bredde <= 150:
            continue
        if ulik > 0.2 * hoyde or ulik > 0.04 * abs(t1[1]) or f[1] > b[1]:
            continue
        tid = max(b[0] - t1[0], t2[0] - b[0]) / max(1, min(b[0] - t1[0], t2[0] - b[0]))
        if tid > 4:
            continue
        topp = max(t1[1], t2[1])
        u = _utfall(c, t2[0] + 1, lambda i: b[1], topp + 0.01 * abs(topp), bredde)
        if u is None:
            continue
        slutt = u[1] if u[1] is not None else n - 1
        yield dict(type="dobbel_topp", status=u[0], brudd=u[1], sist=t2[3],
                   kvalitet=_poeng(ulik / (0.2 * hoyde), (tid - 1) / 3),
                   punkter=[(x[0], x[1]) for x in (f, t1, b, t2)],
                   linjer=[[(b[0], b[1]), (slutt, b[1])]],
                   merker=[(t1[0], t1[1], "Topp 1"), (t2[0], t2[1], "Topp 2")],
                   nivaa=b[1], maal=b[1] - hoyde)


def _trekant(p, c, n):
    for k in range(0, len(p) - 4):
        v = p[k:k + 5]
        if n - 1 - v[-1][0] > 60:
            continue
        x0, x1 = v[0][0], v[-1][0]
        if not 15 <= x1 - x0 <= 150:
            continue
        topp = np.array([(q[0], q[1]) for q in v if q[2] == 1], float)
        bunn = np.array([(q[0], q[1]) for q in v if q[2] == -1], float)
        ft, fb = np.polyfit(topp[:, 0], topp[:, 1], 1), np.polyfit(bunn[:, 0], bunn[:, 1], 1)
        t, b = (lambda i, f=ft: np.polyval(f, i)), (lambda i, f=fb: np.polyval(f, i))
        w0, w1 = t(x0) - b(x0), t(x1) - b(x1)
        if w0 < 0.05 * c[x0] or w1 <= 0 or w1 > 0.7 * w0:
            continue
        feil = max(np.abs(topp[:, 1] - t(topp[:, 0])).max(), np.abs(bunn[:, 1] - b(bunn[:, 0])).max()) / w0
        if feil > 0.12:
            continue
        idx = np.arange(x0, x1 + 1)
        if np.any(c[idx] > t(idx) + 0.1 * w0) or np.any(c[idx] < b(idx) - 0.1 * w0):
            continue
        dt, db = (t(x1) - t(x0)) / w0, (b(x1) - b(x0)) / w0
        if abs(dt) <= 0.15 and db > 0.15:
            navn, ret = "trekant_stigende", 1
        elif abs(db) <= 0.15 and dt < -0.15:
            navn, ret = "trekant_fallende", -1
        elif dt < -0.15 and db > 0.15:
            navn, ret = "trekant_symmetrisk", 0
        else:
            continue
        spiss = x0 + (x1 - x0) * w0 / (w0 - w1)
        status, brudd = "under dannelse", None
        for i in range(x1 + 1, n):
            if i >= spiss:
                break
            if c[i] > t(i) or c[i] < b(i):
                status, brudd, ret = "bekreftet", i, (1 if c[i] > t(i) else -1)
                break
        if brudd is None and n - 1 >= spiss:
            continue
        slutt = brudd if brudd is not None else n - 1
        nivaa = t(slutt) if ret >= 0 else b(slutt)
        # Forkast hvis kursen har falt tilbake gjennom hele trekanten etter bruddet
        if brudd is not None and (np.any(c[brudd:] < b(brudd)) if ret == 1 else np.any(c[brudd:] > t(brudd))):
            continue
        yield dict(type=navn, status=status, brudd=brudd, sist=v[-1][3], retning=ret,
                   kvalitet=_poeng(feil / 0.12, w1 / w0 / 0.7), punkter=[],
                   linjer=[[(x0, t(x0)), (slutt, t(slutt))], [(x0, b(x0)), (slutt, b(slutt))]],
                   merker=[], nivaa=nivaa, maal=nivaa + ret * w0 if ret else None)


def _speil(f):
    f["type"] = {"hode_skulder": "hode_skulder_omvendt", "dobbel_topp": "dobbel_bunn"}[f["type"]]
    f["punkter"] = [(i, -y) for i, y in f["punkter"]]
    f["linjer"] = [[(i, -y) for i, y in q] for q in f["linjer"]]
    f["merker"] = [(i, -y, t.replace("Topp", "Bunn")) for i, y, t in f["merker"]]
    f["nivaa"], f["maal"] = -f["nivaa"], -f["maal"]
    f["retning"] = 1
    return f


def finn_formasjoner(df):
    """Beste treff per formasjonstype. Ferske bekreftelser prioriteres."""
    h, l, c, atr = (df[k].to_numpy(float) for k in ("High", "Low", "Close", "atr"))
    n, funn = len(c), []
    for mult in (2.0, 3.5):
        p = vendepunkter(h, l, c, atr, mult)
        m = [(i, -y, -t, b) for i, y, t, b in p]
        for finn in (_hode_skulder, _dobbel_topp):
            for f in finn(p, c, n):
                f["retning"] = -1
                funn.append(f)
            funn += [_speil(f) for f in finn(m, -c, n)]
        funn += list(_trekant(p, c, n))
    beste = {}
    for f in funn:
        dato = f["brudd"] if f["brudd"] is not None else f["sist"]
        f["indeks"] = dato
        if f["maal"] is not None and f["maal"] <= 0:
            f["maal"] = None
        nokkel = (dato, f["kvalitet"])
        if f["type"] not in beste or nokkel > (beste[f["type"]]["indeks"], beste[f["type"]]["kvalitet"]):
            beste[f["type"]] = f
    return list(beste.values())


def finn_nivaaer(df, vindu=250, maks=6):
    """Støtte og motstand: kursnivåer der kursen har snudd minst tre ganger."""
    d = df.tail(vindu)
    if len(d) < 40:
        return []
    h, l, c, atr = (d[k].to_numpy(float) for k in ("High", "Low", "Close", "atr"))
    p = sorted(vendepunkter(h, l, c, atr, 1.5), key=lambda q: q[1])
    grupper, tol = [], max(0.012 * c[-1], 0.4 * atr[-1] if np.isfinite(atr[-1]) else 0)
    for q in p:
        if grupper and q[1] - grupper[-1][0][1] <= 2 * tol:
            grupper[-1].append(q)
        else:
            grupper.append([q])
    ut = [dict(nivaa=float(np.mean([q[1] for q in g])), antall=len(g), siste=max(q[0] for q in g))
          for g in grupper if len(g) >= 3]
    ut.sort(key=lambda x: (-x["antall"], abs(x["nivaa"] - c[-1])))
    return ut[:maks]
