import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.linalg import expm_frechet, logm

import pannello_spec3 as p3
from pannello_spec2 import wild, wls

CELLE = p3.CELLE
ATTESI = {"terne": 142855, "senza_bassa": 23776, "senza_alta": 20859, "con_bassa": 22020, "con_alta": 76200}
CONFIG = (("liquid", 480, 64), ("total", 480, 64), ("liquid", 120, 40), ("total", 120, 40))
RAGGI = (1.0, 2.0, 3.0)
CONTRASTI = {"fasce_senza": (1.0, -1.0, 0.0, 0.0), "fasce_con": (0.0, 0.0, 1.0, -1.0), "liquidita_bassa": (1.0, 0.0, -1.0, 0.0), "liquidita_alta": (0.0, 1.0, 0.0, -1.0)}
ESITI = ("calo", "aumento", "media", "calo_ass", "tra", "aumento_ass", "tra_aum", "perdita")
NZ = 7


def quantile(v, w, q):
    o = np.argsort(v, kind="stable")
    cum = np.cumsum(w[o]) / w[o].sum()
    return float(v[o][min(int(np.searchsorted(cum, q)), len(v) - 1)])


def disoccupazione(path):
    a = pd.read_csv(path, dtype={"per": str})
    anno = pd.PeriodIndex(a["per"], freq="M").year
    y = a.groupby(anno)["u"].agg(["mean", "size"])
    y = y[y["size"] == 12]["mean"]
    return pd.Series(y.reindex(y.index + 1).to_numpy() - y.to_numpy(), index=y.index, name="du").dropna()


def altre(core, s):
    rel = core["RELEASE"]
    a = core[core["YEAR"] == rel - 2][["RELEASE", "PID", "HY020"]].rename(columns={"RELEASE": "release", "PID": "pid", "HY020": "reddito0"})
    b = core[core["YEAR"] == rel - 1][["RELEASE", "PID", "HS060"]].rename(columns={"RELEASE": "release", "PID": "pid", "HS060": "hs1"})
    n = len(s)
    s = s.merge(a, on=["release", "pid"], how="left").merge(b, on=["release", "pid"], how="left")
    if len(s) != n:
        raise SystemExit("Chiavi non uniche nelle variabili aggiuntive")
    s["reddito0"] = p3.num(s["reddito0"])
    s["g1"] = p3.group(p3.num(s["hs1"]))
    return s.drop(columns="hs1")


def fascia(s, col, q):
    bassa = np.zeros(len(s), dtype=bool)
    r, w, anno = s[col].to_numpy(), s["w"].to_numpy(), s["t"].to_numpy()
    for a in np.unique(anno):
        i = np.where(anno == a)[0]
        bassa[i] = r[i] <= quantile(r[i], w[i], q)
    return bassa


def nomi(g, bassa):
    return np.where(g == 1, np.where(bassa, "senza_bassa", "senza_alta"), np.where(bassa, "con_bassa", "con_alta"))


def simula(s, seed):
    rng = np.random.default_rng(seed)
    c, x = s["cella"].to_numpy(), s["x"].to_numpy()
    el = pd.Series({"senza_bassa": 0.6, "senza_alta": 1.4, "con_bassa": 0.8, "con_alta": 1.0})[c].to_numpy()
    sd = pd.Series({"senza_bassa": 0.35, "senza_alta": 0.25, "con_bassa": 0.30, "con_alta": 0.20})[c].to_numpy()
    r2 = s["reddito1"].to_numpy() * np.exp(0.02 + el * x / 100.0 + sd * rng.standard_normal(len(s)))
    u = rng.random(len(s))
    s["reddito2"] = np.where(u < 0.004, 0.0, np.where(u < 0.005, -500.0, r2))
    pl = np.clip(np.where(s["g"].to_numpy() == 1, 0.11, 0.05) - 0.5 * x / 100.0, 0.001, 0.9)
    v = rng.random(len(s))
    s["s2"] = np.where(s["s1"].to_numpy() == 1, np.where(v < pl, 2.0, 1.0), np.where(v < 0.4, 1.0, np.where(v < 0.8, 2.0, 3.0)))


def esiti(s):
    r1, r2, w, anno = (s[k].to_numpy() for k in ("reddito1", "reddito2", "w", "t"))
    if not (np.isfinite(r2).all() and (r1 > 0).all()):
        raise SystemExit("Redditi mancanti nel campione")
    rho = r2 / r1
    fattore, media, limiti = np.empty(len(s)), np.empty(len(s)), {}
    for a in np.unique(anno):
        i = anno == a
        fattore[i] = np.sum(w[i] * r2[i]) / np.sum(w[i] * r1[i])
        z = rho[i] / fattore[i]
        basso = [(q, quantile(z, w[i], q / 100.0)) for q in range(2, 11)]
        q0, lo = next((q, v) for q, v in basso if v > 0)
        hi = quantile(z, w[i], 0.98)
        media[i] = 100.0 * np.log(np.clip(z, lo, hi))
        limiti[int(a)] = {"fattore": float(fattore[i][0]), "percentile_inferiore": q0, "limite_inferiore": lo, "limite_superiore": hi, "non_positivi": int((r2[i] <= 0).sum()), "terne": int(i.sum())}
    s["fattore"] = fattore
    s["calo"] = 100.0 * (rho <= 0.92 * fattore)
    s["aumento"] = 100.0 * (rho >= 1.08 * fattore)
    s["calo_ass"] = 100.0 * (rho <= 0.92)
    s["aumento_ass"] = 100.0 * (rho >= 1.08)
    s["tra"] = s["calo"] - s["calo_ass"]
    s["tra_aum"] = s["aumento"] - s["aumento_ass"]
    s["media"] = media
    lav = (s["s1"] == 1) & s["m1"].between(1, 12) & s["m2"].between(1, 12) & s["dist12"].between(10, 14) & s["s2_noto"]
    s["perdita"] = np.where(lav, 100.0 * (s["s2"] == 2), np.nan)
    return limiti


def quota(e, w, cl):
    codes = pd.factorize(cl)[0]
    G = codes.max() + 1
    a = np.bincount(codes, weights=w * e, minlength=G)
    b = np.bincount(codes, weights=w, minlength=G)
    p = a.sum() / b.sum()
    return float(p), float(np.sqrt(G / (G - 1.0) * np.sum(((a - p * b) / b.sum()) ** 2)))


def parte_l(s):
    w, cl = s["w"].to_numpy(), s["t"].to_numpy()
    righe = []
    for c in CELLE + ["tutti"]:
        m = np.ones(len(s), dtype=bool) if c == "tutti" else (s["cella"] == c).to_numpy()
        riga = {"cella": c, "terne": int(m.sum())}
        for k in ("calo", "aumento", "calo_ass", "aumento_ass", "media"):
            riga[k], riga["es_" + k] = quota(s[k].to_numpy()[m], w[m], cl[m])
        lav = m & s["perdita"].notna().to_numpy()
        riga["perdita"], riga["es_perdita"] = quota(s["perdita"].to_numpy()[lav], w[lav], cl[lav])
        riga["terne_lavoro"] = int(lav.sum())
        righe.append(riga)
    liv = pd.DataFrame(righe).set_index("cella")
    pezzi = {"terne": s.groupby(["t", "cella"]).size().unstack("cella").reindex(columns=CELLE)}
    sw = s.groupby(["t", "cella"])["w"].sum().unstack("cella").reindex(columns=CELLE)
    for k in ("calo", "aumento", "calo_ass", "aumento_ass", "media"):
        pezzi[k] = (s[k] * s["w"]).groupby([s["t"], s["cella"]]).sum().unstack("cella").reindex(columns=CELLE) / sw
    anni = pd.concat({k: v for k, v in pezzi.items()}, axis=1)
    anni.columns = ["%s_%s" % c for c in anni.columns]
    anni.insert(0, "fattore_aggregato", s.groupby("t")["fattore"].first())
    anni.insert(0, "crescita_aggregata", s.groupby("t")["x"].first())
    return liv, anni


def equazione(d, ycol, xcol="x", ccol="cella", pesi=True, ritardi=False, rng=None, B=999):
    d = d[d[ycol].notna() & d[xcol].notna() & d[ccol].isin(CELLE)]
    if ritardi:
        d = d[d[["rit1", "rit2", "rit3"]].notna().all(axis=1)]
    y, x, m0, cl, c = d[ycol].to_numpy().astype(float), d[xcol].to_numpy().astype(float), d["m0"].to_numpy(), d["t"].to_numpy(), d[ccol].to_numpy()
    w = d["w"].to_numpy() if pesi else np.ones(len(d))
    mesi = [m for m in np.unique(m0) if m != 5 and (m0 == m).sum() >= 200]
    if len(mesi) and np.isin(m0, mesi).all():
        mesi.remove(max(mesi, key=lambda m: int((m0 == m).sum())))
    ind = [c == k for k in CELLE]
    cols = ind + [m0 == m for m in mesi]
    if ritardi:
        cols += [d["rit%d" % j].to_numpy() for j in (1, 2, 3)]
    base = np.column_stack(cols).astype(float)
    X = np.column_stack([base] + [x * i for i in ind])
    b, V, A = wls(X, y, w, cl)
    K = X.shape[1]
    bb, VV = b[K - 4:], V[K - 4:, K - 4:]
    out = {"n": int(len(d)), "anni": int(len(np.unique(cl))), "regressori": int(K), "mesi": [int(m) for m in mesi],
           "carichi": bb.tolist(), "es": np.sqrt(np.diag(VV)).tolist(), "cov": VV.tolist(), "contrasti": {}}
    for nome, v in CONTRASTI.items():
        v = np.array(v)
        se = float(np.sqrt(v @ VV @ v))
        out["contrasti"][nome] = {"stima": float(v @ bb), "es": se, "t": float(v @ bb) / se}
    if rng is not None:
        cf = np.zeros(K)
        cf[K - 4], cf[K - 3] = 1.0, -1.0
        Xr = np.column_stack([base, x * (ind[0] | ind[1]), x * ind[2], x * ind[3]])
        out["p_selvaggio"] = float(wild(X, Xr, y, w, cl, cf, A, rng, B))
    return out


def classi(P):
    G = logm(P).real
    unit = lambda i, j: np.eye(NZ)[i][:, None] * (np.eye(NZ)[j] - np.eye(NZ)[i])[None, :]
    free = np.array([unit(i, j).ravel() for i in range(NZ) for j in range(NZ) if j != i]).T
    bd = np.array([expm_frechet(G, unit(i, j), compute_expm=False).ravel() for i in range(NZ) for j in (i - 1, i + 1) if 0 <= j < NZ]).T
    up, dn = np.triu(P, 1), np.tril(P, -1)
    d1 = up + dn
    d1 = d1 - np.diag(d1.sum(1))
    d2 = up - dn
    d2 = d2 - np.diag(d2.sum(1))
    return (("nascita e morte", bd), ("libere", free), ("README", np.stack([d1.ravel(), d2.ravel()], axis=1)))


def whiten(C, Z, mass, P, T):
    R = C.shape[0]
    blocks = []
    for g in range(2):
        for t in range(T):
            wgt = (mass[g, t][:, None] / P).ravel()
            L = np.linalg.cholesky(Z.T @ (wgt[:, None] * Z))
            blocks.append(np.linalg.solve(L, (C[:, g, t].reshape(R, -1) @ Z).T).T)
    return np.hstack(blocks)


def solve(gp, Mp, d, V=None, r=None):
    B = np.vstack([gp[None], Mp])
    U, s, _ = np.linalg.svd(B, full_matrices=False)
    k = int((s > s[0] * 1e-12).sum())
    US = (U * s)[:, :k]
    b0, B1 = US[0], US[1:]
    if V is None:
        _, s1, V1 = np.linalg.svd(B1, full_matrices=False)
        keep = V1[s1 > s1[0] * 1e-10]
        a = b0 - (b0 @ keep.T) @ keep
        return (.5 * d * d / float(a @ a) if a @ a > 1e-14 * (b0 @ b0) else np.inf), np.inf
    Nm = B1.T @ np.linalg.solve(V, B1)

    def y_of(lam):
        z = np.linalg.solve(np.eye(k) + lam * Nm, b0)
        return z * (d / (b0 @ z))

    y = y_of(0.0)
    if y @ Nm @ y <= r * r:
        return .5 * float(y @ y), 0.0
    lo, hi = 0.0, 1.0 / np.trace(Nm)
    while True:
        y = y_of(hi)
        if y @ Nm @ y <= r * r:
            break
        lo, hi = hi, hi * 10
        if hi > 1e40:
            return np.inf, np.inf
    for _ in range(200):
        mid = np.sqrt(lo * hi) if lo > 0 else hi / 2
        y = y_of(mid)
        if y @ Nm @ y <= r * r:
            hi = mid
        else:
            lo = mid
        if hi - lo <= 1e-12 * hi:
            break
    y = y_of(hi)
    return .5 * float(y @ y), float(hi)


def centrato(gp, Mp, d, V, r, c, pareggio):
    B = np.vstack([gp[None], Mp])
    U, s, _ = np.linalg.svd(B, full_matrices=False)
    k = int((s > s[0] * 1e-12).sum())
    US = (U * s)[:, :k]
    b0, B1 = US[0], US[1:]
    W = np.linalg.inv(V)
    Nm, h = B1.T @ W @ B1, B1.T @ W @ c
    lam_n, Q = np.linalg.eigh(Nm)
    lam_n = np.clip(lam_n, 0.0, None)
    hq, bq = Q.T @ h, Q.T @ b0

    def dist2(y):
        e = B1 @ y - c
        return float(e @ W @ e)

    def y_of(lam):
        a = 1.0 / (1.0 + lam * lam_n)
        if not pareggio:
            return Q @ (lam * a * hq)
        mu = (lam * np.sum(bq * a * hq) - d) / np.sum(bq * a * bq)
        return Q @ (a * (lam * hq - mu * bq))

    if pareggio:
        KKT = np.block([[2 * Nm, b0[:, None]], [b0[None], np.zeros((1, 1))]])
        ystar = np.linalg.lstsq(KKT, np.r_[2 * h, d], rcond=None)[0][:k]
    else:
        ystar = np.linalg.lstsq(Nm, h, rcond=None)[0]
    rmin = float(np.sqrt(max(dist2(ystar), 0.0)))
    y = y_of(0.0)
    if dist2(y) <= r * r:
        return .5 * float(y @ y), rmin
    if rmin > r:
        return np.inf, rmin
    lo, hi = 0.0, 1.0 / np.trace(Nm)
    while dist2(y_of(hi)) > r * r:
        lo, hi = hi, hi * 10
        if hi > 1e60:
            return .5 * float(ystar @ ystar), rmin
    for _ in range(400):
        mid = np.sqrt(lo * hi) if lo > 0 else hi / 2
        if dist2(y_of(mid)) <= r * r:
            hi = mid
        else:
            lo = mid
        if hi - lo <= 1e-12 * hi:
            break
    y = y_of(hi)
    return .5 * float(y @ y), rmin


def macchina(path, lag):
    D = np.load(path)
    P = D["P"]
    mass, d, cm = D["mass_%d" % lag], float(D["d_ann_%d" % lag]), D["cellmass_%d" % lag]
    Pq = np.zeros((2, 4))
    Pq[0, :2] = cm[0] / cm[0].sum()
    Pq[1, 2:] = cm[1] / cm[1].sum()
    chiavi = ["calo8", "aumento8", "media"]
    C = np.concatenate([D["Gf_%d" % lag], D["g_ann_%d" % lag][None]] + [D["rows_%s_%d" % (k, lag)] for k in chiavi])
    T = D["Gf_%d" % lag].shape[0]
    out = {"d": d, "Pq": Pq, "xm": float(D["x_model"]), "xa": float(D["agg_cum"]), "classi": {},
           "livelli": {k: D["lev_%s_%d" % (k, lag)].ravel().tolist() for k in chiavi}}
    for nome, Z in classi(P):
        Wm = whiten(C, Z, mass, P, T)
        Aw, gw = Wm[:T], Wm[T]
        _, sv, Vt = np.linalg.svd(Aw, full_matrices=False)
        keep = Vt[sv > sv[0] * 1e-11]
        proj = lambda R: R - (R @ keep.T) @ keep
        gp = proj(gw[None])[0]
        obs = [proj(Wm[T + 1 + 4 * i:T + 5 + 4 * i]) for i in range(3)]
        out["classi"][nome] = {"gp": gp, "calo": obs[0], "aumento": obs[1], "media": obs[2], "soli_aggregati": .5 * d * d / float(gp @ gp)}
    out["K0"] = out["classi"]["libere"]["soli_aggregati"]
    return out


def esercizio_c(mac, b, V, b12, v12, Pq_ecv, etichette):
    righe = []
    d, K0 = mac["d"], mac["K0"]
    for conv, f in (("redditi", mac["xm"]), ("prodotto", mac["xa"])):
        for quote, Pq in (("modello", mac["Pq"]), ("ecv", Pq_ecv)):
            Pq3 = np.kron(np.eye(3), Pq)
            insiemi = (("principale", ("calo",), b * f, V * f * f, Pq), ("estensione", ("calo", "aumento", "media"), b12 * f, np.diag(v12) * f * f, Pq3))
            for ins, chiavi, c4, V4, Pm in insiemi:
                c2, V2 = Pm @ c4, Pm @ V4 @ Pm.T
                dist4 = float(np.sqrt(c4 @ np.linalg.solve(V4, c4)))
                dist2 = float(np.sqrt(c2 @ np.linalg.solve(V2, c2)))
                for nome, cl in mac["classi"].items():
                    M4 = np.vstack([cl[k] for k in chiavi])
                    M2 = Pm @ M4
                    for r in RAGGI:
                        k4, k2 = solve(cl["gp"], M4, d, V4, r)[0], solve(cl["gp"], M2, d, V2, r)[0]
                        e4, m4 = centrato(cl["gp"], M4, d, V4, r, c4, False)
                        e2, m2 = centrato(cl["gp"], M2, d, V2, r, c2, False)
                        p4, n4 = centrato(cl["gp"], M4, d, V4, r, c4, True)
                        p2, n2 = centrato(cl["gp"], M2, d, V2, r, c2, True)
                        righe.append({**etichette, "conversione": conv, "quote": quote, "insieme": ins, "classe": nome, "raggio": r,
                                      "K0": K0, "soli_aggregati": cl["soli_aggregati"], "distanza_riferimento_4": dist4, "distanza_riferimento_2": dist2,
                                      "K2": k2, "K4": k4, "G": k4 / k2,
                                      "rientro_2": e2, "rientro_4": e4, "pareggio_2": p2, "pareggio_4": p4,
                                      "aggiuntivo_2": p2 - e2, "aggiuntivo_4": p4 - e4, "raggio_minimo_pareggio_2": n2, "raggio_minimo_pareggio_4": n4})
    return righe


def riga_carichi(stima, esito, r):
    out = {"stima": stima, "esito": esito, "n": r["n"], "anni": r["anni"]}
    for i, c in enumerate(CELLE):
        out["carico_" + c], out["es_" + c] = r["carichi"][i], r["es"][i]
    for nome, v in r["contrasti"].items():
        out[nome], out["es_" + nome], out["t_" + nome] = v["stima"], v["es"], v["t"]
    out["p_selvaggio"] = r.get("p_selvaggio", np.nan)
    return out


def stampa(nome, r):
    k = r["contrasti"]["fasce_senza"]
    print("%-40s n %7d anni %2d | carichi %s | contrasto principale %8.4f (%.4f) t %6.2f%s" % (
        nome, r["n"], r["anni"], " ".join("%8.4f (%.4f)" % (b, e) for b, e in zip(r["carichi"], r["es"])), k["stima"], k["es"], k["t"],
        " | p selvaggio %.3f" % r["p_selvaggio"] if "p_selvaggio" in r else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", required=True)
    ap.add_argument("--aggregati", required=True)
    ap.add_argument("--modelli", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seme", type=int, required=True)
    ap.add_argument("--B", type=int, default=999)
    ap.add_argument("--prova", type=int, default=None)
    args = ap.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    np.set_printoptions(linewidth=220, precision=4, suppress=True)
    x = p3.crescita(args.aggregati)
    du = disoccupazione(args.aggregati)
    core = p3.carica(args.core, esiti=args.prova is None)
    _, s, _ = p3.prepara(core, x)
    conta = {"terne": int(len(s)), **{k: int(v) for k, v in s.groupby("cella").size().items()}}
    if conta != ATTESI:
        raise SystemExit("Il campione non coincide con il passo 2: %s" % conta)
    s = altre(core, s)
    if args.prova is not None:
        if not (s["reddito2"].isna().all() and s["s2"].isna().all()):
            raise SystemExit("Esiti veri in memoria durante la prova")
        simula(s, args.prova)
        print("PROVA SU ESITI SIMULATI, seme %d: nessun esito vero entra nei calcoli" % args.prova)
    else:
        print("APERTURA UNICA DELLA SPECIFICAZIONE 3: esiti veri")
    print("Seme del ricampionamento %d, estrazioni %d" % (args.seme, args.B))
    print("Campione: %d terne, anni t %d-%d; celle %s" % (len(s), s["t"].min(), s["t"].max(), {k: conta[k] for k in CELLE}))
    limiti = esiti(s)
    s["du"] = s["t"].map(du)
    for j in (1, 2, 3):
        s["rit%d" % j] = (s["t"] - j).map(x)
    R = {"seme": args.seme, "estrazioni": args.B, "prova": args.prova, "campione": conta, "anni": limiti}
    print("\n=== FATTORE AGGREGATO E LIMITI DELLA MEDIA, PER ANNO t ===")
    print(pd.DataFrame(limiti).T.round(4).to_string())

    print("\n=== PARTE L: LIVELLI PER CELLA (quote ponderate in percentuale; errori standard per gruppi di anno) ===")
    liv, anni = parte_l(s)
    print(liv.round(3).to_string())
    R["parte_l"] = liv.reset_index().to_dict("records")
    q = s.groupby("cella")["w"].sum().reindex(CELLE).to_numpy()
    Pq_ecv = np.zeros((2, 4))
    Pq_ecv[0, :2] = q[:2] / q[:2].sum()
    Pq_ecv[1, 2:] = q[2:] / q[2:].sum()
    R["quote_ecv"] = Pq_ecv.tolist()

    print("\n=== PARTE V: CARICHI CICLICI PER CELLA (punti per 1%% di redditi da lavoro reali aggregati; celle: %s) ===" % ", ".join(CELLE))
    rng = np.random.default_rng(args.seme)
    V_ = {"calo": equazione(s, "calo", rng=rng, B=args.B)}
    for k in ESITI[1:]:
        V_[k] = equazione(s, k)
    for k in ESITI:
        stampa(k, V_[k])
    R["parte_v"] = V_
    pr = V_["calo"]
    b, Vb = np.array(pr["carichi"]), np.array(pr["cov"])
    print("Matrice di covarianza dei quattro carichi dei cali relativi:")
    print(Vb)
    print("Correlazioni:")
    print(Vb / np.sqrt(np.outer(np.diag(Vb), np.diag(Vb))))
    for k in ("calo", "aumento"):
        ass, tra = ("calo_ass", "tra") if k == "calo" else ("aumento_ass", "tra_aum")
        scarto = np.max(np.abs(np.array(V_[k]["carichi"]) - np.array(V_[ass]["carichi"]) - np.array(V_[tra]["carichi"])))
        print("Scomposizione, %s: relativo = assoluto + fra le soglie, scarto massimo %.2e" % (k, scarto))
        for i, c in enumerate(CELLE):
            print("   %-12s relativo %8.4f (%.4f) = assoluto %8.4f (%.4f) + fra le soglie %8.4f (%.4f)" % (
                c, V_[k]["carichi"][i], V_[k]["es"][i], V_[ass]["carichi"][i], V_[ass]["es"][i], V_[tra]["carichi"][i], V_[tra]["es"][i]))
        z = [V_[e]["contrasti"]["fasce_senza"] for e in (k, ass, tra)]
        print("   contrasto principale: relativo %8.4f (%.4f) = assoluto %8.4f (%.4f) + fra le soglie %8.4f (%.4f)" % (
            z[0]["stima"], z[0]["es"], z[1]["stima"], z[1]["es"], z[2]["stima"], z[2]["es"]))
    print("Altri contrasti sui cali relativi: %s" % {k: "%.4f (%.4f) t %.2f" % (v["stima"], v["es"], v["t"]) for k, v in pr["contrasti"].items()})

    controlli = {
        "tre ritardi": equazione(s, "calo", ritardi=True),
        "disoccupazione": equazione(s, "calo", xcol="du"),
        "senza t=2019 e t=2020": equazione(s[~s["t"].isin([2019, 2020])], "calo"),
        "2004-2013": equazione(s[s["t"] <= 2013], "calo"),
        "2014-2023": equazione(s[s["t"] >= 2014], "calo"),
        "senza pesi": equazione(s, "calo", pesi=False),
    }
    d = s[s["g1"] >= 0].copy()
    d["cella_g1"] = nomi(d["g1"].to_numpy(), d["bassa"].to_numpy())
    controlli["liquidita' all'intervista t+1"] = equazione(d, "calo", ccol="cella_g1")
    d = s[s["reddito0"].notna()].copy()
    d["cella_r0"] = nomi(d["g"].to_numpy(), fascia(d, "reddito0", 1.0 / 3.0))
    controlli["fascia dal reddito dell'anno t-1"] = equazione(d, "calo", ccol="cella_r0")
    d = s.copy()
    d["cella_med"] = nomi(d["g"].to_numpy(), fascia(d, "reddito1", 0.5))
    controlli["taglio alla mediana"] = equazione(d, "calo", ccol="cella_med")
    controlli["direzione assoluta"] = V_["calo_ass"]
    print("Controlli sui cali relativi")
    for k, v in controlli.items():
        stampa(k, v)
    R["controlli"] = controlli

    print("\n=== ESERCIZIO C ===")
    b12 = np.concatenate([V_[k]["carichi"] for k in ("calo", "aumento", "media")])
    v12 = np.concatenate([np.array(V_[k]["es"]) ** 2 for k in ("calo", "aumento", "media")])
    righe_c, gruppi = [], {}
    for cal, na, T in CONFIG:
        ref = json.load(open(os.path.join(args.modelli, "esercizi_%s_%d_%d.json" % (cal, na, T))))
        for lag in (2, 0):
            mac = macchina(os.path.join(args.modelli, "modello_%s_%d_%d.npz" % (cal, na, T)), lag)
            for nome, cl in mac["classi"].items():
                a = ref["definizioni"][str(lag)]["classi"][nome]["soglie"]["8"]["principale"]["A"]
                k4, k2 = solve(cl["gp"], cl["calo"], mac["d"])[0], solve(cl["gp"], mac["Pq"] @ cl["calo"], mac["d"])[0]
                if abs(k4 / a["K4"] - 1) > 1e-8 or abs(k2 / a["K2"] - 1) > 1e-8:
                    raise SystemExit("Il passo 3 non si ritrova: %s %d %d %s" % (cal, na, lag, nome))
            et = {"calibrazione": cal, "griglia": na, "gruppo_fissato": "fine secondo trimestre" if lag == 2 else "fine quarto trimestre"}
            righe_c += esercizio_c(mac, b, Vb, b12, v12, Pq_ecv, et)
            if lag == 2:
                Pq = mac["Pq"]
                gruppi["%s_%d" % (cal, na)] = {"quote": Pq.tolist(), "carichi": (Pq @ b).tolist(), "es": np.sqrt(np.diag(Pq @ Vb @ Pq.T)).tolist(),
                                              "livelli_modello": mac["livelli"], "crescita_redditi": mac["xm"], "crescita_prodotto": mac["xa"]}
    print("Il passo 3 si ritrova in tutte le configurazioni (costi con momenti esatti, scarto relativo sotto 1e-8)")
    gruppi["ecv"] = {"quote": Pq_ecv.tolist(), "carichi": (Pq_ecv @ b).tolist(), "es": np.sqrt(np.diag(Pq_ecv @ Vb @ Pq_ecv.T)).tolist()}
    R["carichi_di_gruppo"] = gruppi
    print("Carichi dei due gruppi di liquidita' (senza, con), aggregati con la matrice delle quote:")
    for k, v in gruppi.items():
        print("   quote %-10s %s | carichi %8.4f (%.4f) %8.4f (%.4f)" % (k, np.round(np.array(v["quote"])[[0, 0, 1, 1], [0, 1, 2, 3]], 4).tolist(), v["carichi"][0], v["es"][0], v["carichi"][1], v["es"][1]))
    for k in ("liquid_480", "total_480"):
        lm = gruppi[k]["livelli_modello"]
        print("   livelli nel riferimento del modello, %s: cali %s | aumenti %s | medie %s" % (k, np.round(lm["calo8"], 2).tolist(), np.round(lm["aumento8"], 2).tolist(), np.round(lm["media"], 2).tolist()))
    C = pd.DataFrame(righe_c)
    for k in ("soli_aggregati", "K2", "K4", "rientro_2", "rientro_4", "pareggio_2", "pareggio_4", "aggiuntivo_2", "aggiuntivo_4"):
        C[k + "_su_K0"] = C[k] / C["K0"]
    C["famiglie_K2"], C["famiglie_K4"] = 5.411 / C["K2"], 5.411 / C["K4"]
    m = (C["gruppo_fissato"] == "fine secondo trimestre") & (C["conversione"] == "redditi") & (C["quote"] == "modello")
    cols = ["calibrazione", "griglia", "classe", "raggio", "distanza_riferimento_2", "distanza_riferimento_4", "soli_aggregati_su_K0", "K2_su_K0", "K4_su_K0", "G", "famiglie_K2", "famiglie_K4"]
    print("C principale: centro sul riferimento, covarianza stimata; cali relativi; conversione sui redditi; quote del modello; gruppo a fine secondo trimestre")
    print(C[m & (C["insieme"] == "principale")][cols].round(4).to_string(index=False))
    cols2 = ["calibrazione", "griglia", "classe", "raggio", "rientro_2_su_K0", "rientro_4_su_K0", "pareggio_2_su_K0", "pareggio_4_su_K0", "aggiuntivo_2_su_K0", "aggiuntivo_4_su_K0", "raggio_minimo_pareggio_2", "raggio_minimo_pareggio_4"]
    print("C secondario: centro sui carichi stimati")
    print(C[m & (C["insieme"] == "principale")][cols2].round(4).to_string(index=False))
    print("Estensione (cali, aumenti e medie, sole varianze), classe di nascita e morte")
    print(C[m & (C["insieme"] == "estensione") & (C["classe"] == "nascita e morte")][cols + cols2[4:]].round(4).to_string(index=False))
    print("Controlli, classe di nascita e morte, cali relativi, raggio 2: conversione, quote e definizione del gruppo")
    n = (C["insieme"] == "principale") & (C["classe"] == "nascita e morte") & (C["raggio"] == 2.0)
    print(C[n][["calibrazione", "griglia", "gruppo_fissato", "conversione", "quote", "distanza_riferimento_2", "distanza_riferimento_4", "K2_su_K0", "K4_su_K0", "G", "rientro_2_su_K0", "rientro_4_su_K0", "aggiuntivo_2_su_K0", "aggiuntivo_4_su_K0"]].round(4).to_string(index=False))
    R["esercizio_c"] = C.to_dict("records")

    print("\n=== LETTURA FISSATA PRIMA DELL'APERTURA ===")
    k = pr["contrasti"]["fasce_senza"]
    voce = "netto" if abs(k["t"]) > 4 else "indicativo" if abs(k["t"]) >= 2 else "le due fasce non si distinguono a questa precisione"
    print("Contrasto principale (senza liquidita': fascia bassa meno fascia alta, cali relativi): %.4f, errore standard %.4f, rapporto %.2f, p del ricampionamento selvaggio %.3f -> %s" % (k["stima"], k["es"], k["t"], pr["p_selvaggio"], voce))
    for e in ("calo_ass", "media"):
        z = V_[e]["contrasti"]["fasce_senza"]
        print("   stesso contrasto, %s: %.4f (%.4f), rapporto %.2f" % (e, z["stima"], z["es"], z["t"]))
    g = C[m & (C["insieme"] == "principale") & (C["classe"] == "nascita e morte") & (C["raggio"] == 2.0) & (C["calibrazione"] == "liquid") & (C["griglia"] == 480)].iloc[0]
    voce = "la distinzione per reddito aggiunge informazione alla precisione dell'ECV" if g["G"] >= 1.25 else "guadagno modesto" if g["G"] >= 1.05 else "nessun guadagno apprezzabile a questa precisione"
    print("G dell'esercizio C principale (liquid, nascita e morte, raggio 2): %.4f, con K per due gruppi %.4f e K per quattro celle %.4f in multipli di K0 (soli aggregati %.4f) -> %s" % (
        g["G"], g["K2_su_K0"], g["K4_su_K0"], g["soli_aggregati_su_K0"], voce))
    dove = lambda v: "esterno" if v > 2 else "interno"
    print("Distanza del riferimento dai carichi stimati: %.3f con quattro celle (%s all'ellissoide di raggio 2), %.3f con due gruppi (%s)" % (
        g["distanza_riferimento_4"], dove(g["distanza_riferimento_4"]), g["distanza_riferimento_2"], dove(g["distanza_riferimento_2"])))
    print("C secondario nella stessa configurazione, in multipli di K0: rientro %.4f e %.4f, pareggio %.4f e %.4f, costo aggiuntivo del pareggio %.4f e %.4f (due gruppi, quattro celle)" % (
        g["rientro_2_su_K0"], g["rientro_4_su_K0"], g["pareggio_2_su_K0"], g["pareggio_4_su_K0"], g["aggiuntivo_2_su_K0"], g["aggiuntivo_4_su_K0"]))
    R["lettura"] = {"contrasto": k, "p_selvaggio": pr["p_selvaggio"], "G": float(g["G"]), "K2_su_K0": float(g["K2_su_K0"]), "K4_su_K0": float(g["K4_su_K0"]),
                    "distanza_4": float(g["distanza_riferimento_4"]), "distanza_2": float(g["distanza_riferimento_2"])}

    tag = "prova" if args.prova is not None else "apertura"
    os.makedirs(args.out, exist_ok=True)
    json.dump(R, open(os.path.join(args.out, "%s_spec3_risultati.json" % tag), "w"), indent=1, default=float)
    liv.to_csv(os.path.join(args.out, "%s_spec3_livelli.csv" % tag))
    anni.to_csv(os.path.join(args.out, "%s_spec3_livelli_per_anno.csv" % tag))
    righe = [riga_carichi("principale", e, V_[e]) for e in ESITI] + [riga_carichi(n_, "calo", v) for n_, v in controlli.items() if n_ != "direzione assoluta"]
    pd.DataFrame(righe).to_csv(os.path.join(args.out, "%s_spec3_carichi.csv" % tag), index=False)
    C.to_csv(os.path.join(args.out, "%s_spec3_esercizio_c.csv" % tag), index=False)


if __name__ == "__main__":
    main()
