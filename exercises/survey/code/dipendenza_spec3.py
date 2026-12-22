import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import apertura_spec3 as ap
import pannello_spec3 as p3
from pannello_spec2 import csum, wild

CELLE = p3.CELLE
IMPRONTA = "815512a86f955dad6fe91bcd3ef01480b597e21ef52baa8c3990c7e85d504157"
RITARDI = (1, 2)
RAGGI = (2.0, 3.0)
CALIBRAZIONI = (("liquid", 480, 64), ("total", 480, 64))
SOGLIE = (4.0, 2.0)
CRITICI = ((0.0, 2.15), (0.3, 2.56), (0.5, 2.84), (0.8, 3.08))


def disegno(d):
    d = d[d["calo"].notna() & d["x"].notna() & d["cella"].isin(CELLE)]
    y, x, m0, cl, c = d["calo"].to_numpy().astype(float), d["x"].to_numpy().astype(float), d["m0"].to_numpy(), d["t"].to_numpy(), d["cella"].to_numpy()
    w = d["w"].to_numpy()
    mesi = [m for m in np.unique(m0) if m != 5 and (m0 == m).sum() >= 200]
    if len(mesi) and np.isin(m0, mesi).all():
        mesi.remove(max(mesi, key=lambda m: int((m0 == m).sum())))
    ind = [c == k for k in CELLE]
    base = np.column_stack(ind + [m0 == m for m in mesi]).astype(float)
    return base, np.column_stack([x * i for i in ind]), y, w, cl, c


def punteggi(X, y, w, cl):
    XtW = X.T * w
    A = np.linalg.inv(XtW @ X)
    b = A @ (XtW @ y)
    anni, codes = np.unique(cl, return_inverse=True)
    S = csum(X * (w * (y - X @ b))[:, None], codes, len(anni))
    N, K = X.shape
    G = len(anni)
    return b, A, S, anni, (G / (G - 1.0)) * ((N - 1.0) / (N - K))


def varianza(A, S, anni, L, fac):
    O = S.T @ S
    for l in range(1, L + 1):
        i = np.where(anni[l:] - anni[:-l] == l)[0]
        Gm = S[i + l].T @ S[i]
        O = O + (1.0 - l / (L + 1.0)) * (Gm + Gm.T)
    return A @ O @ A * fac


def autocorrelazioni(psi, anni):
    out = []
    for l in RITARDI:
        i = np.where(anni[l:] - anni[:-l] == l)[0]
        out.append(float(np.sum(psi[i + l] * psi[i]) / np.sum(psi * psi)))
    return out


def scosse(res, w, cl, c, anni):
    out = np.zeros((len(anni), 4))
    for j, k in enumerate(CELLE):
        m = c == k
        codes = np.searchsorted(anni, cl[m])
        out[:, j] = np.bincount(codes, weights=w[m] * res[m], minlength=len(anni)) / np.bincount(codes, weights=w[m], minlength=len(anni))
    return out


def centrate(u, anni):
    u = u - u.mean()
    out = []
    for l in RITARDI:
        i = np.where(anni[l:] - anni[:-l] == l)[0]
        out.append(float(np.sum(u[i + l] * u[i]) / np.sum(u * u)))
    return out


def tenuta(t):
    passate = [rho for rho, critico in CRITICI if abs(t) > critico]
    return "nessuna" if not passate else "fino a %.1f" % max(passate)


def nullo(v):
    return np.linalg.svd(np.asarray(v, dtype=float)[None])[2][1:].T


def senza_anno(s, stat):
    righe, carichi = [], []
    for a in sorted(s["t"].unique()):
        r = ap.equazione(s[s["t"] != a], "calo")
        bb, VV = np.array(r["carichi"]), np.array(r["cov"])
        riga = {"anno_tolto": int(a), "terne": r["n"], "regressori": r["regressori"]}
        for i, c in enumerate(CELLE):
            riga["carico_" + c] = float(bb[i])
        for nome, v in stat.items():
            riga[nome], riga["es_" + nome] = float(v @ bb), float(np.sqrt(v @ VV @ v))
        righe.append(riga)
        carichi.append(bb)
    return pd.DataFrame(righe), np.array(carichi)


def ridotto(gp, M):
    B = np.vstack([gp[None], M])
    U, sv, _ = np.linalg.svd(B, full_matrices=False)
    k = int((sv > sv[0] * 1e-12).sum())
    US = (U * sv)[:, :k]
    return US[0], US[1:]


def rientro(b0, B1, W, c, r):
    if c @ W @ c <= r * r:
        return np.zeros(len(b0))
    N, h = B1.T @ W @ B1, B1.T @ W @ c
    y = lambda lam: np.linalg.solve(np.eye(len(b0)) + lam * N, lam * h)
    q = lambda lam: (B1 @ y(lam) - c) @ W @ (B1 @ y(lam) - c) - r * r
    hi = 1.0 / np.trace(N)
    while q(hi) > 0:
        hi *= 10
    return y(brentq(q, 0.0, hi, xtol=1e-300, rtol=1e-14))


def chiusura(gp, M, d, V, r, c, A, phiE):
    costo = lambda phi: ap.centrato(gp, M, phi * d, V, r, c, True)[0]
    if costo(phiE) > A * (1 + 1e-12):
        return np.nan
    passo, lo, hi = 0.25, phiE, phiE + 0.25
    while costo(hi) <= A:
        passo *= 2
        lo, hi = hi, hi + passo
    for _ in range(60):
        mid = .5 * (lo + hi)
        if costo(mid) <= A:
            lo = mid
        else:
            hi = mid
    return lo


def divario(mac, b, V, etichette):
    righe = []
    d, K0, f, Pq = mac["d"], mac["K0"], mac["xm"], mac["Pq"]
    cl = mac["classi"]["nascita e morte"]
    A, gp = cl["soli_aggregati"], cl["gp"]
    yA = gp * (d / float(gp @ gp))
    for insieme, M, V_, c in (("due gruppi", Pq @ cl["calo"], Pq @ V @ Pq.T * f * f, Pq @ b * f), ("quattro celle", cl["calo"], V * f * f, b * f)):
        b0, B1 = ridotto(gp, M)
        W = np.linalg.inv(V_)
        for r in RAGGI:
            yE = rientro(b0, B1, W, c, r)
            phiE = float(b0 @ yE) / d
            T = ap.centrato(gp, M, d, V_, r, c, True)[0]
            righe.append({**etichette, "insieme": insieme, "raggio": r, "distanza_riferimento": float(np.sqrt(c @ W @ c)),
                          "raggio_del_pareggio_libero": float(np.sqrt((M @ yA - c) @ W @ (M @ yA - c))),
                          "soli_aggregati": A / K0, "rientro": .5 * float(yE @ yE) / K0, "pareggio": T / K0, "pareggio_in_piu": T / A - 1.0,
                          "chiusura_al_rientro": phiE, "divario_residuo_minimo": 1.0 - chiusura(gp, M, d, V_, r, c, A, phiE)})
    return righe


def voce(t):
    return "netto" if abs(t) > SOGLIE[0] else "indicativo" if abs(t) >= SOGLIE[1] else "non distinguibile"


def main():
    par = argparse.ArgumentParser()
    par.add_argument("--core", required=True)
    par.add_argument("--aggregati", required=True)
    par.add_argument("--modelli", required=True)
    par.add_argument("--registro", required=True)
    par.add_argument("--divario", default=None)
    par.add_argument("--out", required=True)
    par.add_argument("--seme", type=int, required=True)
    par.add_argument("--B", type=int, default=999)
    par.add_argument("--prova", type=int, default=None)
    args = par.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    np.set_printoptions(linewidth=220, precision=5, suppress=True)
    if hashlib.sha256(open(ap.__file__, "rb").read()).hexdigest() != IMPRONTA:
        raise SystemExit("Lo script dell'apertura non e' quello registrato")
    reg = json.load(open(args.registro))
    if reg["prova"] != args.prova or reg["seme"] != args.seme or reg["estrazioni"] != args.B:
        raise SystemExit("Il registro non corrisponde a questa esecuzione")
    x = p3.crescita(args.aggregati)
    core = p3.carica(args.core, esiti=args.prova is None)
    _, s, _ = p3.prepara(core, x)
    conta = {"terne": int(len(s)), **{k: int(v) for k, v in s.groupby("cella").size().items()}}
    if conta != ap.ATTESI:
        raise SystemExit("Il campione non coincide con quello dell'apertura: %s" % conta)
    if args.prova is not None:
        if not (s["reddito2"].isna().all() and s["s2"].isna().all()):
            raise SystemExit("Esiti veri in memoria durante la prova")
        ap.simula(s, args.prova)
        print("PROVA SU ESITI SIMULATI, seme %d: nessun esito vero entra nei calcoli" % args.prova)
    else:
        print("CONTROLLO ESPLORATIVO SULLA DIPENDENZA FRA ANNI: esiti veri, dopo l'apertura")
    print("Seme del ricampionamento %d, estrazioni %d" % (args.seme, args.B))
    print("Campione: %d terne, anni t %d-%d; celle %s" % (len(s), s["t"].min(), s["t"].max(), {k: conta[k] for k in CELLE}))
    ap.esiti(s)

    print("\n=== LA REGRESSIONE DELL'APERTURA SI RITROVA ===")
    r0 = ap.equazione(s, "calo", rng=np.random.default_rng(args.seme), B=args.B)
    rr = reg["parte_v"]["calo"]
    scarti = {"carichi": float(np.max(np.abs(np.array(r0["carichi"]) - np.array(rr["carichi"])))),
              "covarianza": float(np.max(np.abs(np.array(r0["cov"]) - np.array(rr["cov"])))),
              "p_selvaggio": abs(r0["p_selvaggio"] - rr["p_selvaggio"])}
    print("Scarti dal registro: carichi %.2e, covarianza %.2e, p del ricampionamento %.2e" % (scarti["carichi"], scarti["covarianza"], scarti["p_selvaggio"]))
    if max(scarti.values()) > 1e-9:
        raise SystemExit("La regressione dell'apertura non si ritrova")
    base, Z, y, w, cl, cella = disegno(s)
    X = np.column_stack([base, Z])
    K = X.shape[1]
    b, A, S, anni, fac = punteggi(X, y, w, cl)
    E = scosse(y - X @ b, w, cl, cella, anni)
    V = {L: varianza(A, S, anni, L, fac)[K - 4:, K - 4:] for L in (0,) + RITARDI}
    bb = b[K - 4:]
    scarti["disegno_carichi"] = float(np.max(np.abs(bb - np.array(r0["carichi"]))))
    scarti["disegno_covarianza"] = float(np.max(np.abs(V[0] - np.array(r0["cov"]))))
    print("Disegno ricostruito: regressori %d, anni %d, consecutivi %s; scarti da quella regressione: carichi %.2e, covarianza con ritardo 0 %.2e" % (
        K, len(anni), bool(np.all(np.diff(anni) == 1)), scarti["disegno_carichi"], scarti["disegno_covarianza"]))
    if K != r0["regressori"] or max(scarti["disegno_carichi"], scarti["disegno_covarianza"]) > 1e-9:
        raise SystemExit("Il disegno ricostruito non coincide con quello dell'apertura")
    autov = {L: float(np.linalg.eigvalsh(V[L]).min()) for L in V}
    if min(autov.values()) <= 0:
        raise SystemExit("Una matrice di covarianza non e' definita positiva: %s" % autov)

    mac = {cal: ap.macchina(os.path.join(args.modelli, "modello_%s_%d_%d.npz" % (cal, na, T)), 2) for cal, na, T in CALIBRAZIONI}
    Pq = mac["liquid"]["Pq"]
    if np.max(np.abs(Pq - np.array(reg["carichi_di_gruppo"]["liquid_480"]["quote"]))) > 1e-12:
        raise SystemExit("Le quote del modello non sono quelle del registro")
    stat = {"principale": np.array([1.0, -1.0, 0.0, 0.0]), "standardizzato": np.array([1.0, 2.0, -1.0, -2.0]) / 3.0, "quote_modello": Pq[0] - Pq[1]}
    print("Pesi delle tre statistiche sulle celle %s:" % ", ".join(CELLE))
    for nome, v in stat.items():
        print("   %-15s %s" % (nome, np.round(v, 6).tolist()))

    print("\n=== STIME TOGLIENDO UN ANNO ALLA VOLTA ===")
    T1, carichi1 = senza_anno(s, stat)
    print(T1.round(4).to_string(index=False))
    G = len(T1)
    Vj = (G - 1.0) / G * (carichi1 - bb).T @ (carichi1 - bb)
    print("Regressori nelle %d stime: %s" % (G, sorted(T1["regressori"].unique().tolist())))

    print("\n=== VARIANZE CON CORRELAZIONE FRA ANNI VICINI (nucleo di Bartlett sui punteggi per anno) ===")
    for L in V:
        print("Ritardo massimo %d: errori standard dei quattro carichi %s | autovalore minimo %.3e" % (L, np.round(np.sqrt(np.diag(V[L])), 4).tolist(), autov[L]))
    print("Jackknife per anno: errori standard dei quattro carichi %s" % np.round(np.sqrt(np.diag(Vj)), 4).tolist())

    righe = []
    for nome, v in stat.items():
        cf = np.zeros(K)
        cf[K - 4:] = v
        p = float(wild(X, np.column_stack([base, Z @ nullo(v)]), y, w, cl, cf, A, np.random.default_rng(args.seme), args.B))
        stima = float(v @ bb)
        es = {"anno": float(np.sqrt(v @ V[0] @ v)), "ritardo_1": float(np.sqrt(v @ V[1] @ v)), "ritardo_2": float(np.sqrt(v @ V[2] @ v)), "jackknife": float(np.sqrt(v @ Vj @ v))}
        rho = autocorrelazioni(S @ (A @ cf), anni)
        rho_s = centrate(E @ v, anni)
        t1 = T1[nome].to_numpy()
        j = int(np.argmax(np.abs(t1 - stima)))
        riga = {"statistica": nome, "stima": stima}
        for k, e in es.items():
            riga["es_" + k], riga["rapporto_" + k] = e, stima / e
        riga.update({"p_selvaggio": p, "autocorrelazione_punteggi_1": rho[0], "autocorrelazione_punteggi_2": rho[1],
                     "autocorrelazione_scosse_1": rho_s[0], "autocorrelazione_scosse_2": rho_s[1],
                     "minimo_senza_un_anno": float(t1.min()), "massimo_senza_un_anno": float(t1.max()),
                     "anno_piu_influente": int(T1["anno_tolto"].iloc[j]), "stima_senza_quell_anno": float(t1[j]),
                     "segno_stabile": bool(np.all(np.sign(t1) == np.sign(stima))),
                     "rapporto_minimo_senza_un_anno": float(np.min(np.abs(t1 / T1["es_" + nome].to_numpy()))),
                     "es_massimo": max(es.values()), "rapporto_prudente": stima / max(es.values()), "lettura": voce(stima / max(es.values())),
                     "tenuta_al_5_per_cento": tenuta(stima / es["jackknife"])})
        righe.append(riga)
    T2 = pd.DataFrame(righe)
    print("\n=== LE TRE STATISTICHE ===")
    print(T2.set_index("statistica").T.to_string())
    print("Scosse per anno e cella (medie ponderate dei residui, punti percentuali): deviazione standard per cella %s" % np.round(E.std(axis=0, ddof=1), 3).tolist())
    print("Valori critici simulati al 5%% per il rapporto con l'errore standard jackknife, per autocorrelazione delle scosse fra anni: %s" % ", ".join("%.1f: %.2f" % c for c in CRITICI))
    scarti["p_principale"] = abs(float(T2.loc[T2["statistica"] == "principale", "p_selvaggio"].iloc[0]) - rr["p_selvaggio"])
    print("Il p del contrasto principale con il vincolo generale differisce da quello del registro di %.2e" % scarti["p_principale"])

    print("\n=== DIVARIO MINIMO CON LE COVARIANZE ALTERNATIVE (classe di nascita e morte, griglia 480, conversione sui redditi, quote del modello; costi in multipli di K0) ===")
    if np.linalg.eigvalsh(Vj).min() <= 0:
        raise SystemExit("La covarianza jackknife non e' definita positiva")
    righe = []
    for cal, na, _ in CALIBRAZIONI:
        for nome, Vc in (("per anno", V[0]), ("ritardo 1", V[1]), ("ritardo 2", V[2]), ("jackknife", Vj)):
            righe += divario(mac[cal], bb, Vc, {"calibrazione": cal, "griglia": na, "covarianza": nome})
    T3 = pd.DataFrame(righe)
    print(T3.round(4).to_string(index=False))
    if args.divario is not None:
        D = pd.read_csv(args.divario)
        D = D[(D["griglia"] == 480) & (D["conversione"] == "redditi") & (D["quote"] == "modello") & (D["classe"] == "nascita e morte")]
        z = T3[T3["covarianza"] == "per anno"].merge(D, on=["calibrazione", "insieme", "raggio"], suffixes=("", "_registro"))
        scarti["divario"] = float(np.max(np.abs(z["divario_residuo_minimo"] - z["divario_residuo_minimo_registro"])))
        scarti["pareggio"] = float(np.max(np.abs(z["pareggio"] - z["pareggio_registro"])))
        print("Con la covarianza per anno il calcolo del 21 dicembre si ritrova in %d righe: scarto sul divario %.2e, sul pareggio %.2e" % (len(z), scarti["divario"], scarti["pareggio"]))
        if len(z) != 8 or max(scarti["divario"], scarti["pareggio"]) > 1e-6:
            raise SystemExit("Il calcolo del divario del 21 dicembre non si ritrova")

    tag = "prova_dipendenza" if args.prova is not None else "dipendenza"
    os.makedirs(args.out, exist_ok=True)
    R = {"seme": args.seme, "estrazioni": args.B, "prova": args.prova, "campione": conta, "anni": anni.tolist(), "regressori": int(K), "fattore": fac,
         "pesi": {k: v.tolist() for k, v in stat.items()}, "carichi": bb.tolist(), "covarianze": {str(L): V[L].tolist() for L in V}, "covarianza_jackknife": Vj.tolist(),
         "scosse": E.tolist(), "critici": [list(c) for c in CRITICI],
         "scarti": scarti, "statistiche": T2.to_dict("records"), "senza_un_anno": T1.to_dict("records"), "divario": T3.to_dict("records")}
    json.dump(R, open(os.path.join(args.out, "%s_spec3_risultati.json" % tag), "w"), indent=1, default=float)
    T1.to_csv(os.path.join(args.out, "%s_spec3_anni.csv" % tag), index=False)
    T2.to_csv(os.path.join(args.out, "%s_spec3_statistiche.csv" % tag), index=False)
    T3.to_csv(os.path.join(args.out, "%s_spec3_divario.csv" % tag), index=False)


if __name__ == "__main__":
    main()
