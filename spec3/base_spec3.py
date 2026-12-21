import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd

import apertura_spec3 as ap
import dipendenza_spec3 as dip
import pannello_spec3 as p3
from pannello_spec2 import wild

CELLE = p3.CELLE
IMPRONTE = ((ap, "815512a86f955dad6fe91bcd3ef01480b597e21ef52baa8c3990c7e85d504157"), (dip, "e2f6d073bbd3745487b4d59e4acec93dc95d2aee79e87e110a82b9ed3369c0f6"))
ULTIMO_BASE_2004 = 2008
ULTIMO_RILASCIO_BASE_2004 = 2010
ESITI = ("calo", "aumento", "media", "calo_ass")
VARIANTI = ("apertura", "salto", "base_2013")
CRITICI = {"salto": ((0.0, 2.22), (0.3, 2.58), (0.5, 2.91), (0.8, 3.35)), "base_2013": ((0.0, 2.27), (0.3, 2.69), (0.5, 3.06), (0.8, 3.44))}
CRITICI_SPOSTAMENTO = {"salto": ((0.0, 1.15), (0.3, 1.19), (0.5, 1.22), (0.8, 1.24)), "base_2013": ((0.0, 1.47), (0.3, 1.57), (0.5, 1.61), (0.8, 1.73))}


def basi(path, s):
    k = pd.read_parquet(path, columns=["RELEASE", "BASE"]).drop_duplicates()
    mappa = {int(r): int(b) for r, b in zip(k["RELEASE"], k["BASE"])}
    if len(mappa) != len(k) or any(b != (2004 if r <= ULTIMO_RILASCIO_BASE_2004 else 2013) for r, b in mappa.items()):
        raise SystemExit("Le basi dei rilasci non sono quelle attese: %s" % mappa)
    base = s["release"].map(mappa)
    if not ((base == 2004) == (s["t"] <= ULTIMO_BASE_2004)).all():
        raise SystemExit("La base 2004 non coincide con gli anni t fino al %d" % ULTIMO_BASE_2004)
    t = s.groupby([base.rename("base"), "cella"]).size().unstack("cella").reindex(columns=CELLE)
    t["terne"] = t.sum(axis=1)
    t["anni"] = s.groupby(base)["t"].nunique()
    t["crescita_media"] = s.groupby([base, "t"])["x"].first().groupby(level=0).mean()
    return mappa, t


def campione(s, variante):
    return s[s["t"] > ULTIMO_BASE_2004] if variante == "base_2013" else s


def stima(d, ycol, variante):
    base, Z, y, w, cl, c = dip.disegno(d)
    if len(y) != len(d):
        raise SystemExit("Il disegno scarta osservazioni")
    y = d[ycol].to_numpy().astype(float)
    if variante == "salto":
        prima = cl <= ULTIMO_BASE_2004
        base = np.column_stack([base] + [(c == k) & prima for k in CELLE]).astype(float)
    X = np.column_stack([base, Z])
    b, A, S, anni, fac = dip.punteggi(X, y, w, cl)
    K = X.shape[1]
    V = A @ (S.T @ S) @ A * fac
    out = {"b": b[K - 4:], "V": V[K - 4:, K - 4:], "infl": (S @ A)[:, K - 4:], "anni": anni, "K": K, "n": len(y), "fac": fac}
    if variante == "salto":
        out["salti"], out["es_salti"] = b[K - 8:K - 4], np.sqrt(np.diag(V)[K - 8:K - 4])
    return out, (X, base, Z, y, w, cl, A)


def senza_anno(d, ycol, variante):
    anni = np.array(sorted(d["t"].unique()))
    r = [stima(d[d["t"] != a], ycol, variante)[0] for a in anni]
    return {"anni": anni, "b": np.array([q["b"] for q in r]), "V": np.array([q["V"] for q in r]), "K": [q["K"] for q in r]}


def jack(B1, b):
    G = len(B1)
    return (G - 1.0) / G * (B1 - b).T @ (B1 - b)


def tenuta(t, critici):
    passate = [rho for rho, critico in critici if abs(t) > critico]
    return "nessuna" if not passate else "fino a %.1f" % max(passate)


def p_selvaggio(mat, v, seme, B):
    X, base, Z, y, w, cl, A = mat
    cf = np.zeros(X.shape[1])
    cf[-4:] = v
    return float(wild(X, np.column_stack([base, Z @ dip.nullo(v)]), y, w, cl, cf, A, np.random.default_rng(seme), B))


def riga(variante, esito, nome, v, p, j, p0, j0):
    stima_, es_anno = float(v @ p["b"]), float(np.sqrt(v @ p["V"] @ v))
    t1 = j["b"] @ v
    G = len(t1)
    dev = t1 - stima_
    es_j = float(np.sqrt((G - 1.0) / G * np.sum(dev ** 2)))
    quote = dev ** 2 / np.sum(dev ** 2)
    i = int(np.argmax(np.abs(dev)))
    es1 = np.sqrt(np.einsum("i,gij,j->g", v, j["V"], v))
    es_max = max(es_anno, es_j)
    out = {"variante": variante, "esito": esito, "statistica": nome, "terne": p["n"], "anni": G, "regressori": p["K"], "stima": stima_,
           "es_anno": es_anno, "rapporto_anno": stima_ / es_anno, "es_jackknife": es_j, "rapporto_jackknife": stima_ / es_j,
           "minimo_senza_un_anno": float(t1.min()), "massimo_senza_un_anno": float(t1.max()), "anno_piu_influente": int(j["anni"][i]), "stima_senza_quell_anno": float(t1[i]),
           "quota_varianza_anno_piu_influente": float(quote[i]), "quota_varianza_2011": float(quote[j["anni"] == 2011].sum()),
           "segno_stabile": bool(np.all(np.sign(t1) == np.sign(stima_))), "rapporto_minimo_senza_un_anno": float(np.min(np.abs(t1 / es1))),
           "es_massimo": es_max, "rapporto_prudente": stima_ / es_max, "lettura": dip.voce(stima_ / es_max)}
    if variante != "apertura":
        s0 = float(v @ p0["b"])
        t0 = j0["b"] @ v
        G0 = len(t0)
        es_j0 = float(np.sqrt((G0 - 1.0) / G0 * np.sum((t0 - s0) ** 2)))
        delta = stima_ - s0
        pos = {int(a): k for k, a in enumerate(j["anni"])}
        t1a = np.array([t1[pos[int(a)]] if int(a) in pos else stima_ for a in j0["anni"]])
        es_d = float(np.sqrt((G0 - 1.0) / G0 * np.sum((t1a - t0 - delta) ** 2)))
        psi = -(p0["infl"] @ v)
        psi[np.isin(p0["anni"], p["anni"])] += p["infl"] @ v
        out.update({"stima_apertura": s0, "es_jackknife_apertura": es_j0, "spostamento": delta, "es_spostamento_anno": float(np.sqrt(np.sum(psi ** 2) * p0["fac"])),
                    "es_spostamento_jackknife": es_d, "rapporto_spostamento": delta / es_d,
                    "base": "non dipende dalla base" if np.sign(stima_) == np.sign(s0) and abs(delta) <= es_j0 else "dipende dalla base"})
    return out


def guadagno(mac, V):
    cl = mac["classi"]["nascita e morte"]
    f, Pq, d = mac["xm"], mac["Pq"], mac["d"]
    k4 = ap.solve(cl["gp"], cl["calo"], d, V * f * f, 2.0)[0]
    k2 = ap.solve(cl["gp"], Pq @ cl["calo"], d, Pq @ V @ Pq.T * f * f, 2.0)[0]
    return {"K2_su_K0": k2 / mac["K0"], "K4_su_K0": k4 / mac["K0"], "G": k4 / k2}


def main():
    par = argparse.ArgumentParser()
    par.add_argument("--core", required=True)
    par.add_argument("--aggregati", required=True)
    par.add_argument("--modelli", required=True)
    par.add_argument("--registro", required=True)
    par.add_argument("--dipendenza", required=True)
    par.add_argument("--out", required=True)
    par.add_argument("--seme", type=int, required=True)
    par.add_argument("--B", type=int, default=999)
    par.add_argument("--prova", type=int, default=None)
    args = par.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    np.set_printoptions(linewidth=220, precision=5, suppress=True)
    for modulo, impronta in IMPRONTE:
        if hashlib.sha256(open(modulo.__file__, "rb").read()).hexdigest() != impronta:
            raise SystemExit("Uno script importato non e' quello registrato: %s" % os.path.basename(modulo.__file__))
    reg, regd = json.load(open(args.registro)), json.load(open(args.dipendenza))
    for r in (reg, regd):
        if r["prova"] != args.prova or r["seme"] != args.seme or r["estrazioni"] != args.B:
            raise SystemExit("Un registro non corrisponde a questa esecuzione")
    x = p3.crescita(args.aggregati)
    core = p3.carica(args.core, esiti=args.prova is None)
    _, s, _ = p3.prepara(core, x)
    conta = {"terne": int(len(s)), **{k: int(v) for k, v in s.groupby("cella").size().items()}}
    if conta != ap.ATTESI:
        raise SystemExit("Il campione non coincide con quello dell'apertura: %s" % conta)
    mappa, per_base = basi(args.core, s)
    if args.prova is not None:
        if not (s["reddito2"].isna().all() and s["s2"].isna().all()):
            raise SystemExit("Esiti veri in memoria durante la prova")
        ap.simula(s, args.prova)
        print("PROVA SU ESITI SIMULATI, seme %d: nessun esito vero entra nei calcoli" % args.prova)
    else:
        print("CONTROLLO ESPLORATIVO SULLA BASE DEI REDDITI: esiti veri, dopo l'apertura")
    print("Seme del ricampionamento %d, estrazioni %d" % (args.seme, args.B))
    print("Campione: %d terne, anni t %d-%d; celle %s" % (len(s), s["t"].min(), s["t"].max(), {k: conta[k] for k in CELLE}))
    ap.esiti(s)

    print("\n=== BASI DEI REDDITI ===")
    print("Rilasci a base 2004: %s | a base 2013: %s" % (sorted(r for r, b in mappa.items() if b == 2004), sorted(r for r, b in mappa.items() if b == 2013)))
    print("Terne per base e cella; la base 2004 coincide con gli anni t fino al %d" % ULTIMO_BASE_2004)
    print(per_base.round(3).to_string())

    print("\n=== L'APERTURA E IL CONTROLLO SULLA DIPENDENZA SI RITROVANO ===")
    r0 = ap.equazione(s, "calo", rng=np.random.default_rng(args.seme), B=args.B)
    rr = reg["parte_v"]["calo"]
    scarti = {"carichi": float(np.max(np.abs(np.array(r0["carichi"]) - np.array(rr["carichi"])))),
              "covarianza": float(np.max(np.abs(np.array(r0["cov"]) - np.array(rr["cov"])))),
              "p_selvaggio": abs(r0["p_selvaggio"] - rr["p_selvaggio"])}
    mac = {cal: ap.macchina(os.path.join(args.modelli, "modello_%s_%d_%d.npz" % (cal, na, T)), 2) for cal, na, T in dip.CALIBRAZIONI}
    Pq = mac["liquid"]["Pq"]
    stat = {"principale": np.array([1.0, -1.0, 0.0, 0.0]), "standardizzato": np.array([1.0, 2.0, -1.0, -2.0]) / 3.0, "quote_modello": Pq[0] - Pq[1]}
    scarti["pesi"] = float(max(np.max(np.abs(v - np.array(regd["pesi"][k]))) for k, v in stat.items()))
    ris = {}
    for variante in VARIANTI:
        d = campione(s, variante)
        ris[variante] = {}
        for esito in ESITI:
            pieno, mat = stima(d, esito, variante)
            ris[variante][esito] = {"pieno": pieno, "mat": mat if esito == "calo" else None, "senza": senza_anno(d, esito, variante)}
            ris[variante][esito]["Vj"] = jack(ris[variante][esito]["senza"]["b"], pieno["b"])
    a = ris["apertura"]
    scarti["disegno_carichi"] = float(max(np.max(np.abs(a[e]["pieno"]["b"] - np.array(reg["parte_v"][e]["carichi"]))) for e in ESITI))
    scarti["disegno_covarianza"] = float(max(np.max(np.abs(a[e]["pieno"]["V"] - np.array(reg["parte_v"][e]["cov"]))) for e in ESITI))
    scarti["jackknife"] = float(np.max(np.abs(a["calo"]["Vj"] - np.array(regd["covarianza_jackknife"]))))
    rb = ap.equazione(campione(s, "base_2013"), "calo")
    scarti["base_2013"] = float(max(np.max(np.abs(ris["base_2013"]["calo"]["pieno"]["b"] - np.array(rb["carichi"]))), np.max(np.abs(ris["base_2013"]["calo"]["pieno"]["V"] - np.array(rb["cov"])))))
    print("Scarti dal registro dell'apertura: carichi %.2e, covarianza %.2e, p del ricampionamento %.2e" % (scarti["carichi"], scarti["covarianza"], scarti["p_selvaggio"]))
    print("Disegno ricostruito, quattro esiti: carichi %.2e, covarianza %.2e | jackknife del controllo sulla dipendenza %.2e | pesi delle statistiche %.2e" % (
        scarti["disegno_carichi"], scarti["disegno_covarianza"], scarti["jackknife"], scarti["pesi"]))
    print("Soli anni a base 2013: scarto dalla funzione dell'apertura sullo stesso campione %.2e" % scarti["base_2013"])
    if max(scarti.values()) > 1e-9:
        raise SystemExit("L'apertura o il controllo sulla dipendenza non si ritrovano")
    print("Pesi delle tre statistiche sulle celle %s:" % ", ".join(CELLE))
    for nome, v in stat.items():
        print("   %-15s %s" % (nome, np.round(v, 6).tolist()))

    print("\n=== CARICHI PER CELLA (punti per 1% di redditi da lavoro reali aggregati; errore standard per anno, poi jackknife) ===")
    for esito in ESITI:
        for variante in VARIANTI:
            q = ris[variante][esito]
            print("%-9s %-10s terne %6d anni %2d regressori %2d (senza un anno: %s) | %s" % (
                esito, variante, q["pieno"]["n"], len(q["senza"]["anni"]), q["pieno"]["K"], sorted(set(q["senza"]["K"])),
                " ".join("%8.4f (%.4f; %.4f)" % z for z in zip(q["pieno"]["b"], np.sqrt(np.diag(q["pieno"]["V"])), np.sqrt(np.diag(q["Vj"]))))))
        q = ris["salto"][esito]["pieno"]
        print("%-9s salti di livello per cella fino al %d, punti: %s" % (esito, ULTIMO_BASE_2004, " ".join("%8.3f (%.3f)" % z for z in zip(q["salti"], q["es_salti"]))))

    righe = []
    for variante in VARIANTI:
        for esito in ESITI:
            q, q0 = ris[variante][esito], a[esito]
            for nome, v in stat.items():
                r = riga(variante, esito, nome, v, q["pieno"], q["senza"], q0["pieno"], q0["senza"])
                if esito == "calo":
                    r["p_selvaggio"] = p_selvaggio(q["mat"], v, args.seme, args.B)
                    r["tenuta_al_5_per_cento"] = tenuta(r["rapporto_jackknife"], dip.CRITICI if variante == "apertura" else CRITICI[variante])
                    if variante != "apertura":
                        r["spostamento_oltre_il_critico"] = tenuta(r["rapporto_spostamento"], CRITICI_SPOSTAMENTO[variante])
                righe.append(r)
    T2 = pd.DataFrame(righe)
    z = T2[(T2["variante"] == "apertura") & (T2["esito"] == "calo")].merge(pd.DataFrame(regd["statistiche"]), on="statistica", suffixes=("", "_registro"))
    scarti["statistiche"] = float(max(np.max(np.abs(z[k] - z[k + "_registro"])) for k in ("stima", "es_anno", "es_jackknife", "p_selvaggio")))
    print("\n=== LE STATISTICHE ===")
    print("Le tre statistiche dell'apertura sui cali relativi si ritrovano nel registro del controllo sulla dipendenza: scarto %.2e" % scarti["statistiche"])
    if len(z) != 3 or scarti["statistiche"] > 1e-9:
        raise SystemExit("Le statistiche del controllo sulla dipendenza non si ritrovano")
    for esito in ESITI:
        print("Esito: %s" % esito)
        print(T2[T2["esito"] == esito].drop(columns=["esito", "terne", "anni", "regressori"]).set_index(["variante", "statistica"]).T.to_string())
    print("Valori critici simulati al 5%% per il rapporto con l'errore standard jackknife, per autocorrelazione delle scosse fra anni: %s" % {
        k: ", ".join("%.1f: %.2f" % c for c in v) for k, v in {"apertura": dip.CRITICI, **CRITICI}.items()})
    print("Valori critici simulati al 5%% per il rapporto dello spostamento: %s" % {k: ", ".join("%.1f: %.2f" % c for c in v) for k, v in CRITICI_SPOSTAMENTO.items()})

    righe = []
    for variante in VARIANTI:
        for esito in ESITI:
            q = ris[variante][esito]["senza"]
            for g, anno in enumerate(q["anni"]):
                r = {"variante": variante, "esito": esito, "anno_tolto": int(anno), "regressori": q["K"][g]}
                for i, c in enumerate(CELLE):
                    r["carico_" + c] = float(q["b"][g, i])
                for nome, v in stat.items():
                    r[nome], r["es_" + nome] = float(v @ q["b"][g]), float(np.sqrt(v @ q["V"][g] @ v))
                righe.append(r)
    T1 = pd.DataFrame(righe)
    print("\n=== STIME TOGLIENDO UN ANNO ALLA VOLTA, CALI RELATIVI ===")
    print(T1[T1["esito"] == "calo"].pivot(index="anno_tolto", columns="variante", values=list(stat)).round(4).to_string())

    print("\n=== DIVARIO MINIMO (classe di nascita e morte, griglia 480, conversione sui redditi, quote del modello; costi in multipli di K0) ===")
    righe, righe_g = [], []
    for variante in VARIANTI:
        q = ris[variante]["calo"]
        if min(np.linalg.eigvalsh(q["pieno"]["V"]).min(), np.linalg.eigvalsh(q["Vj"]).min()) <= 0:
            raise SystemExit("Una matrice di covarianza non e' definita positiva: %s" % variante)
        for cal, na, _ in dip.CALIBRAZIONI:
            for nome, Vc in (("per anno", q["pieno"]["V"]), ("jackknife", q["Vj"])):
                et = {"variante": variante, "calibrazione": cal, "griglia": na, "covarianza": nome}
                righe += dip.divario(mac[cal], q["pieno"]["b"], Vc, et)
                righe_g.append({**et, **guadagno(mac[cal], Vc)})
    T3, T4 = pd.DataFrame(righe), pd.DataFrame(righe_g)
    print(T3.round(4).to_string(index=False))
    z = T3[T3["variante"] == "apertura"].merge(pd.DataFrame(regd["divario"]), on=["calibrazione", "covarianza", "insieme", "raggio"], suffixes=("", "_registro"))
    scarti["divario"] = float(np.max(np.abs(z["divario_residuo_minimo"] - z["divario_residuo_minimo_registro"])))
    scarti["pareggio"] = float(np.max(np.abs(z["pareggio"] - z["pareggio_registro"])))
    print("Con i carichi dell'apertura il divario del controllo sulla dipendenza si ritrova in %d righe: scarto sul divario %.2e, sul pareggio %.2e" % (len(z), scarti["divario"], scarti["pareggio"]))
    if len(z) != 16 or max(scarti["divario"], scarti["pareggio"]) > 1e-6:
        raise SystemExit("Il divario del controllo sulla dipendenza non si ritrova")
    print("Costo con il centro sul riferimento, raggio 2, due gruppi e quattro celle, e rapporto G")
    print(T4.round(4).to_string(index=False))

    print("\n=== SPOSTAMENTO DEL CENTRO E DISTANZA DAL PAREGGIO MENO COSTOSO ===")
    centro, segno = [], []
    for variante in VARIANTI[1:]:
        delta = ris[variante]["calo"]["pieno"]["b"] - a["calo"]["pieno"]["b"]
        for nome, Vc in (("per anno", a["calo"]["pieno"]["V"]), ("jackknife", a["calo"]["Vj"])):
            centro.append({"variante": variante, "covarianza_apertura": nome, "quattro_celle": float(np.sqrt(delta @ np.linalg.solve(Vc, delta))),
                           "due_gruppi": float(np.sqrt((Pq @ delta) @ np.linalg.solve(Pq @ Vc @ Pq.T, Pq @ delta)))})
    v = stat["standardizzato"]
    for cal, _, _ in dip.CALIBRAZIONI:
        cl = mac[cal]["classi"]["nascita e morte"]
        m = float(v @ (cl["calo"] @ (cl["gp"] * (mac[cal]["d"] / float(cl["gp"] @ cl["gp"]))))) / mac[cal]["xm"]
        for variante in VARIANTI:
            r = T2[(T2["variante"] == variante) & (T2["esito"] == "calo") & (T2["statistica"] == "standardizzato")].iloc[0]
            segno.append({"calibrazione": cal, "variante": variante, "contrasto_al_pareggio_meno_costoso": m, "stima": float(r["stima"]), "es_jackknife": float(r["es_jackknife"]),
                          "distanza_in_errori_standard": (m - float(r["stima"])) / float(r["es_jackknife"])})
    T5, T6 = pd.DataFrame(centro), pd.DataFrame(segno)
    print("Distanza fra i carichi della variante e quelli dell'apertura, nella metrica delle covarianze dell'apertura")
    print(T5.round(4).to_string(index=False))
    print("Contrasto standardizzato: distanza dal pareggio meno costoso con i soli aggregati, in errori standard jackknife")
    print(T6.round(4).to_string(index=False))

    tag = "prova_base" if args.prova is not None else "base"
    os.makedirs(args.out, exist_ok=True)
    R = {"seme": args.seme, "estrazioni": args.B, "prova": args.prova, "campione": conta, "ultimo_anno_base_2004": ULTIMO_BASE_2004, "basi_dei_rilasci": mappa,
         "terne_per_base": per_base.reset_index().to_dict("records"), "pesi": {k: v.tolist() for k, v in stat.items()},
         "critici": {"apertura": [list(c) for c in dip.CRITICI], **{k: [list(c) for c in v] for k, v in CRITICI.items()}},
         "critici_spostamento": {k: [list(c) for c in v] for k, v in CRITICI_SPOSTAMENTO.items()}, "scarti": scarti,
         "varianti": {variante: {esito: {"anni": q["senza"]["anni"].tolist(), "regressori": q["pieno"]["K"], "terne": q["pieno"]["n"], "carichi": q["pieno"]["b"].tolist(),
                                          "covarianza_anno": q["pieno"]["V"].tolist(), "covarianza_jackknife": q["Vj"].tolist(),
                                          **({"salti": q["pieno"]["salti"].tolist(), "es_salti": q["pieno"]["es_salti"].tolist()} if variante == "salto" else {})}
                                  for esito, q in ris[variante].items()} for variante in VARIANTI},
         "statistiche": T2.to_dict("records"), "senza_un_anno": T1.to_dict("records"), "divario": T3.to_dict("records"), "guadagno": T4.to_dict("records"),
         "centro": T5.to_dict("records"), "solo_segno": T6.to_dict("records")}
    json.dump(R, open(os.path.join(args.out, "%s_spec3_risultati.json" % tag), "w"), indent=1, default=float)
    T1.to_csv(os.path.join(args.out, "%s_spec3_anni.csv" % tag), index=False)
    T2.to_csv(os.path.join(args.out, "%s_spec3_statistiche.csv" % tag), index=False)
    T3.to_csv(os.path.join(args.out, "%s_spec3_divario.csv" % tag), index=False)


if __name__ == "__main__":
    main()
