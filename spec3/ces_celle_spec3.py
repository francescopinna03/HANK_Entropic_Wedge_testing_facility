import argparse
import csv
import glob
import math
import os
from array import array
from collections import Counter

import numpy as np

CAMPI = ["a0030", "b7040_quintile", "wgt", "c3220"] + ["c3250_%d" % j for j in range(1, 9)] + ["c3251_%d" % j for j in range(1, 11)] + ["c7010"]
SEI = ("BE", "DE", "ES", "FR", "IT", "NL")
QUINTILI = (1, 2, 3, 4, 5)
PRINCIPALI = ("senza_bassa", "senza_alta", "con_bassa", "con_alta", "senza", "con", "bassa", "alta", "tutti")
GRUPPI = PRINCIPALI + tuple("senza_q%d" % k for k in QUINTILI) + tuple("con_q%d" % k for k in QUINTILI)
ESITI = (("giu", "calo"), ("su", "aumento"))
ESCLUSA = 40
ULTIMA_PUBBLICATA = 81
CONTRASTI = {
    "fasce_senza": {"senza_bassa": 1.0, "senza_alta": -1.0},
    "fasce_con": {"con_bassa": 1.0, "con_alta": -1.0},
    "liquidita_bassa": {"senza_bassa": 1.0, "con_bassa": -1.0},
    "liquidita_alta": {"senza_alta": 1.0, "con_alta": -1.0},
    "liquidita_quote_uguali": {"senza_bassa": 0.4, "senza_alta": 0.6, "con_bassa": -0.4, "con_alta": -0.6},
    "liquidita_gruppi": {"senza": 1.0, "con": -1.0},
    "composizione": {"senza": 1.0, "con": -1.0, "senza_bassa": -0.4, "senza_alta": -0.6, "con_bassa": 0.4, "con_alta": 0.6},
    **{"liquidita_q%d" % k: {"senza_q%d" % k: 1.0, "con_q%d" % k: -1.0} for k in QUINTILI},
    "liquidita_quintili_uguali": {**{"senza_q%d" % k: 0.2 for k in QUINTILI}, **{"con_q%d" % k: -0.2 for k in QUINTILI}},
}
PUBBLICATO = {
    "EA6": {"ondate": 77, "senza": (12.433066, 12.952596), "con": (7.038415, 10.527501), "tutti": (8.499681, 11.173322)},
    "EA11": {"ondate": 53, "senza": (13.471093, 13.825787), "con": (7.518578, 10.914081), "tutti": (9.207521, 11.723802)},
}
CONFRONTO = (
    ("ECV, frequenze realizzate, direzione assoluta (fascia bassa: terzo inferiore)", (27.216, 34.505, 22.239, 27.289), (51.022, 32.195, 52.636, 31.889)),
    ("Modello di riferimento, calibrazione liquid (fascia bassa: terzo inferiore)", (15.947, 22.001, 27.625, 33.408), (31.592, 28.921, 26.064, 15.715)),
)


def numero(v):
    return float(v) if v != "" else math.nan


def leggi(cartella):
    chi, paesi, inventario, reddito, liquidita = {}, {}, [], set(), Counter()
    c_chi, c_paese, c_ondata, c_quintile, c_liquido = array("i"), array("i"), array("i"), array("i"), array("i")
    c_peso, c_su, c_giu, c_ok = array("d"), array("d"), array("d"), array("b")
    for path in sorted(glob.glob(os.path.join(cartella, "*.csv"))):
        with open(path, newline="", encoding="utf-8-sig") as f:
            righe = csv.reader(f)
            col = {c.strip().lower(): j for j, c in enumerate(next(righe))}
            if not all(c in col for c in CAMPI + ["a0010", "a0020"]):
                inventario.append({"file": os.path.basename(path), "tipo": "non mensile, non letto", "righe": "", "prima_ondata": "", "ultima_ondata": ""})
                continue
            reddito |= {c for c in col if c.startswith("b70")}
            ji, jp, jl = col["a0010"], col["a0020"], col["c7010"]
            jj = [col[c] for c in CAMPI]
            n0 = len(c_chi)
            for r in righe:
                v = [numero(r[j]) for j in jj]
                nuovo = v[12:22]
                p = v[4:12] if any(u != u for u in nuovo) else [nuovo[0] + nuovo[1]] + nuovo[2:8] + [nuovo[8] + nuovo[9]]
                c_chi.append(chi.setdefault(r[ji], len(chi)))
                c_paese.append(paesi.setdefault(r[jp].strip().upper(), len(paesi)))
                c_ondata.append(int(v[0]))
                c_quintile.append(int(v[1]) if v[1] == v[1] else 0)
                c_liquido.append(int(v[22]) if v[22] in (0.0, 1.0) else -1)
                c_peso.append(v[2])
                c_ok.append(v[3] == v[3] and abs(sum(p) - 100.0) < 1e-6)
                c_su.append(p[0])
                c_giu.append(p[7])
                liquidita[r[jl].strip()] += 1
            t = c_ondata[n0:]
            inventario.append({"file": os.path.basename(path), "tipo": "mensile", "righe": len(t), "prima_ondata": min(t) if len(t) else "", "ultima_ondata": max(t) if len(t) else ""})
    if not len(c_chi):
        raise SystemExit("Nessun file mensile trovato in %s" % cartella)
    D = {"chi": np.frombuffer(c_chi, dtype=np.intc), "p": np.frombuffer(c_paese, dtype=np.intc), "t": np.frombuffer(c_ondata, dtype=np.intc),
         "q": np.frombuffer(c_quintile, dtype=np.intc), "l": np.frombuffer(c_liquido, dtype=np.intc), "w": np.frombuffer(c_peso, dtype=np.float64),
         "su": np.frombuffer(c_su, dtype=np.float64), "giu": np.frombuffer(c_giu, dtype=np.float64), "ok": np.frombuffer(c_ok, dtype=np.int8).astype(bool)}
    return D, paesi, inventario, sorted(reddito), liquidita


def aree(D, paesi):
    ondate = np.unique(D["t"])
    numero_paesi = {int(t): len(np.unique(D["p"][D["t"] == t])) for t in ondate}
    tutte = np.array([t for t in ondate if t != ESCLUSA])
    undici = np.array([t for t in tutte if numero_paesi[int(t)] >= 11])
    return (("ES", "Spagna", D["p"] == paesi.get("ES", -1), tutte),
            ("EA5", "cinque paesi originari senza la Spagna", np.isin(D["p"], [paesi[k] for k in SEI if k in paesi and k != "ES"]), tutte),
            ("EA6", "sei paesi", np.isin(D["p"], [paesi[k] for k in SEI if k in paesi]), tutte),
            ("EA11", "undici paesi", np.ones(len(D["p"]), dtype=bool), undici))


def stima(D, m):
    i = np.flatnonzero(m)
    ond, ti = np.unique(D["t"][i], return_inverse=True)
    risp, ri = np.unique(D["chi"][i], return_inverse=True)
    W, G = len(ond), len(risp)
    w = D["w"][i]
    senza, q = D["l"][i] == 0, D["q"][i]
    bassa = q <= 2
    app = [senza & bassa, senza & ~bassa, ~senza & bassa, ~senza & ~bassa, senza, ~senza, bassa, ~bassa, np.ones(len(i), dtype=bool)]
    app += [senza & (q == k) for k in QUINTILI] + [~senza & (q == k) for k in QUINTILI]
    S = np.array([np.bincount(ti, weights=w * g, minlength=W) for g in app])
    vuoti = (S <= 0).any(1)
    if vuoti[:len(PRINCIPALI)].any():
        raise SystemExit("Un gruppo principale e' vuoto in almeno un'ondata")
    S[vuoti] = np.nan
    out = {"ondate": ond, "rispondenti": G, "risposte": [int(g.sum()) for g in app], "persone": [int(len(np.unique(ri[g]))) for g in app],
           "minimo_per_ondata": [int(np.bincount(ti[g], minlength=W).min()) for g in app], "quota": (S / S[8]).mean(1),
           "bassa_fra_senza": float((S[0] / S[4]).mean()), "bassa_fra_con": float((S[2] / S[5]).mean()), "vuoti": [GRUPPI[j] for j in np.flatnonzero(vuoti)]}
    for k, nome in ESITI:
        y = D[k][i]
        M = np.array([np.bincount(ti, weights=w * g * y, minlength=W) for g in app]) / S
        U = np.column_stack([np.bincount(ri, weights=g * w * (y - M[j][ti]) / (W * S[j][ti]), minlength=G) for j, g in enumerate(app)])
        out[nome] = (M.mean(1), G / (G - 1.0) * U.T @ U)
    return out


def pubblicato(D, m):
    out = {}
    for nome, g in (("senza", D["l"] == 0), ("con", D["l"] == 1), ("tutti", np.ones(len(m), dtype=bool))):
        i = np.flatnonzero(m & g)
        ond, ti = np.unique(D["t"][i], return_inverse=True)
        S = np.bincount(ti, weights=D["w"][i])
        out[nome] = tuple(float(np.mean(np.bincount(ti, weights=D["w"][i] * D[k][i]) / S)) for k, _ in ESITI)
        out["ondate"] = len(ond)
    return out


def scrivi(path, campi, righe):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(campi)
        for r in righe:
            w.writerow([("%.6g" % r[k]) if isinstance(r[k], float) else r[k] for k in campi])


def main():
    par = argparse.ArgumentParser()
    par.add_argument("--ces", default=os.path.join(os.environ.get("HANK_DATA", os.path.join(os.path.expanduser("~"), "HANK_data")), "ces"))
    par.add_argument("--out", default="ces_spec3")
    args = par.parse_args()
    righe_testo = []

    def dico(s=""):
        print(s)
        righe_testo.append(s)

    D, paesi, inventario, reddito, liquidita = leggi(args.ces)
    ondate = np.unique(D["t"])
    dico("CES DELLA BCE, PARTE DEL PROTOCOLLO \"SPECIFICAZIONE 3\": LIVELLI DEL RISCHIO PERCEPITO PER CELLA")
    dico("Solo livelli sull'insieme delle ondate: nessuna serie nel tempo viene calcolata, stampata o scritta. Nessun microdato esce dalla cartella.")
    dico("File mensili letti: %d | righe %d | rispondenti %d | ondate %d-%d (%d) | paesi %s" % (
        sum(r["tipo"] == "mensile" for r in inventario), len(D["t"]), len(np.unique(D["chi"])), ondate.min(), ondate.max(), len(ondate), " ".join(sorted(paesi))))
    for r in inventario:
        dico("   %-40s %-24s righe %-8s ondate %s-%s" % (r["file"], r["tipo"], r["righe"], r["prima_ondata"], r["ultima_ondata"]))
    dico("Controllo sulle intestazioni: colonne di reddito nei file mensili: %s" % (", ".join(reddito) if reddito else "nessuna"))
    dico("   -> %s" % ("solo il quintile: la fascia bassa sono i due quintili inferiori, come da protocollo" if reddito == ["b7040_quintile"] else "ATTENZIONE: colonne diverse dal solo quintile; lo script usa comunque i due quintili inferiori"))
    dico("Valori di c7010 nei file (0 = non potrebbe far fronte a una spesa imprevista pari a un mese di reddito, 1 = potrebbe): %s" % dict(sorted(liquidita.items())))
    dico("Quintili mancanti: %d | pesi non positivi o mancanti: %d | risposte a intervalli non valide (somma diversa da 100 o previsione puntuale mancante): %d" % (
        int((D["q"] < 1).sum()), int((~(D["w"] > 0)).sum()), int((~D["ok"]).sum())))
    dico("Ondata %d esclusa: nella domanda C3251 gli intervalli sono stati mostrati nell'ordine sbagliato (conferma della BCE del 18 dicembre 2026). Righe escluse: %d" % (ESCLUSA, int((D["t"] == ESCLUSA).sum())))
    if ondate.max() > ULTIMA_PUBBLICATA:
        dico("ATTENZIONE: i file contengono ondate successive alla %d; la verifica con la tabella pubblicata usa solo le ondate fino alla %d" % (ULTIMA_PUBBLICATA, ULTIMA_PUBBLICATA))

    celle, contrasti = [], []
    for sigla, nome, membri, ond in aree(D, paesi):
        if not membri.any() or not len(ond):
            dico("\n=== %s: nessuna riga ===" % nome.upper())
            continue
        dentro = membri & np.isin(D["t"], ond)
        m = dentro & D["ok"] & (D["l"] >= 0) & (D["q"] >= 1) & (D["w"] > 0)
        e = stima(D, m)
        dico("\n=== %s (%s): ondate %d-%d senza la %d, %d ondate ===" % (nome.upper(), sigla, e["ondate"].min(), e["ondate"].max(), ESCLUSA, len(e["ondate"])))
        if sigla in PUBBLICATO:
            pub = pubblicato(D, dentro & D["ok"] & (D["t"] <= ULTIMA_PUBBLICATA))
            rif = PUBBLICATO[sigla]
            scarto = max(abs(pub[g][j] - rif[g][j]) for g in ("senza", "con", "tutti") for j in (0, 1))
            dico("Verifica con la tabella pubblicata nel repository (survey_microdata.csv), per gruppo di liquidita': ondate %d (attese %d), scarto massimo %.6f -> %s" % (
                pub["ondate"], rif["ondate"], scarto, "COINCIDE" if scarto < 5e-5 and pub["ondate"] == rif["ondate"] else "NON COINCIDE"))
            dico("   calcolato: senza %.4f e %.4f | con %.4f e %.4f | tutti %.4f e %.4f (calo, aumento)" % (pub["senza"] + pub["con"] + pub["tutti"]))
            dico("   pubblicato: senza %.4f e %.4f | con %.4f e %.4f | tutti %.4f e %.4f" % (rif["senza"] + rif["con"] + rif["tutti"]))
        dico("Righe nell'area e nelle ondate %d | con risposta valida %d | anche con liquidita' e quintile noti e peso positivo %d | rispondenti %d" % (int(dentro.sum()), int((dentro & D["ok"]).sum()), int(m.sum()), e["rispondenti"]))
        dico("Probabilita' dichiarate di un calo e di un aumento del reddito di almeno l'8% in 12 mesi, in punti percentuali: media delle medie ponderate di ondata; errori standard per gruppi di rispondente")
        dico("   %-12s %9s %11s %12s %7s %8s %7s %9s %7s" % ("gruppo", "risposte", "rispondenti", "minimo/ondata", "quota", "calo", "(es)", "aumento", "(es)"))
        for j, g in enumerate(GRUPPI):
            if j == len(PRINCIPALI):
                dico("   per quintile di reddito, da 1 (il piu' basso) a 5")
            riga = {"area": sigla, "gruppo": g, "ondate": len(e["ondate"]), "risposte": e["risposte"][j], "rispondenti": e["persone"][j], "minimo_per_ondata": e["minimo_per_ondata"][j], "quota": float(e["quota"][j])}
            for _, es in ESITI:
                riga[es], riga["es_" + es] = float(e[es][0][j]), float(np.sqrt(e[es][1][j, j]))
            celle.append(riga)
            dico("   %-12s %9d %11d %12d %7.4f %8.3f %7.3f %9.3f %7.3f" % (g, riga["risposte"], riga["rispondenti"], riga["minimo_per_ondata"], riga["quota"], riga["calo"], riga["es_calo"], riga["aumento"], riga["es_aumento"]))
        if e["vuoti"]:
            dico("ATTENZIONE: gruppi vuoti in almeno un'ondata, non stimati: %s" % ", ".join(e["vuoti"]))
        dico("Quota della fascia bassa: %.4f fra chi e' senza liquidita', %.4f fra chi ne ha" % (e["bassa_fra_senza"], e["bassa_fra_con"]))
        dico("Contrasti (stima, errore standard, rapporto)")
        for c, pesi in CONTRASTI.items():
            idx = [GRUPPI.index(g) for g in pesi]
            v = np.array(list(pesi.values()), dtype=float)
            pezzi = []
            for _, es in ESITI:
                stima_c, es_c = float(v @ e[es][0][idx]), float(np.sqrt(v @ e[es][1][np.ix_(idx, idx)] @ v))
                contrasti.append({"area": sigla, "esito": es, "contrasto": c, "stima": stima_c, "es": es_c, "rapporto": stima_c / es_c})
                pezzi.append("%s %8.3f (%.3f) %7.2f" % (es, stima_c, es_c, stima_c / es_c))
            dico("   %-26s %s" % (c, " | ".join(pezzi)))

    dico("\nLegenda dei contrasti. fasce_senza e fasce_con: fascia bassa meno fascia alta, entro il gruppo di liquidita'. liquidita_bassa e liquidita_alta: senza meno con, entro la fascia.")
    dico("liquidita_quote_uguali: senza meno con, con le stesse quote di fascia (0,4 e 0,6) nei due gruppi. liquidita_gruppi: senza meno con, gruppi interi. composizione: differenza fra gli ultimi due.")
    dico("liquidita_q1 ... liquidita_q5: senza meno con, entro ciascun quintile di reddito. liquidita_quintili_uguali: media dei cinque.")
    dico("Gli errori standard misurano l'errore campionario dell'indagine con la dipendenza entro rispondente. Non misurano la variabilita' fra ondate.")
    dico("\nTermini di confronto registrati il 20 dicembre 2026, celle %s; divario = senza meno con liquidita'" % ", ".join(GRUPPI[:4]))
    for nome, cali, aumenti in CONFRONTO:
        dico("   %-78s cali %s | aumenti %s" % (nome, " ".join("%.1f" % u for u in cali), " ".join("%.1f" % u for u in aumenti)))
        dico("   %-78s divario dei cali: fascia bassa %+.2f, fascia alta %+.2f | degli aumenti: %+.2f, %+.2f" % ("", cali[0] - cali[2], cali[1] - cali[3], aumenti[0] - aumenti[2], aumenti[1] - aumenti[3]))
    dico("La CES chiede la variazione del reddito netto totale della famiglia: il confronto e' con la direzione assoluta dell'ECV.")

    os.makedirs(args.out, exist_ok=True)
    scrivi(os.path.join(args.out, "ces_spec3_celle.csv"), ["area", "gruppo", "ondate", "risposte", "rispondenti", "minimo_per_ondata", "quota", "calo", "es_calo", "aumento", "es_aumento"], celle)
    scrivi(os.path.join(args.out, "ces_spec3_contrasti.csv"), ["area", "esito", "contrasto", "stima", "es", "rapporto"], contrasti)
    scrivi(os.path.join(args.out, "ces_spec3_file.csv"), ["file", "tipo", "righe", "prima_ondata", "ultima_ondata"], inventario)
    with open(os.path.join(args.out, "ces_spec3_riassunto.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(righe_testo) + "\n")
    print("\nScritti in %s: ces_spec3_riassunto.txt, ces_spec3_celle.csv, ces_spec3_contrasti.csv, ces_spec3_file.csv (solo medie, conteggi ed errori standard)" % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
