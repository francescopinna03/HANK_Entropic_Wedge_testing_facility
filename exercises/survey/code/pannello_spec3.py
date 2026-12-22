import argparse
import os

import numpy as np
import pandas as pd

COLS = ["RELEASE", "YEAR", "PID", "PB100", "PB110", "PB140", "RB080", "STATUS3", "HS060", "HY020", "RB063"]
CELLE = ["senza_bassa", "senza_alta", "con_bassa", "con_alta"]
SCENARI = (0.05, 0.10, 0.20)


def num(s):
    return pd.to_numeric(s, errors="coerce").astype("float64").to_numpy()


def group(h):
    return np.where(h == 2, 1, np.where(h == 1, 0, -1))


def crescita(path):
    a = pd.read_csv(path, dtype={"per": str})
    per = pd.PeriodIndex(a["per"], freq="M")
    a["qi"] = per.year * 4 + per.quarter - 1
    q = a.groupby("qi").agg(d1=("d1", "first"), hicp=("hicp", "mean"), n=("u", "size"))
    q = q[q["n"] == 3].copy()
    q["logw"] = 100.0 * np.log(q["d1"] / q["hicp"])
    q["anno"] = q.index // 4
    y = q.groupby("anno").agg(logw=("logw", "mean"), trimestri=("logw", "size"))
    y = y[y["trimestri"] == 4]["logw"]
    return pd.Series(y.reindex(y.index + 1).to_numpy() - y.to_numpy(), index=y.index, name="x").dropna()


def carica(path, esiti=False):
    core = pd.read_parquet(path, columns=COLS)
    core["HY_NOTO"] = core["HY020"].notna()
    st = pd.to_numeric(core["STATUS3"], errors="coerce").astype("float64")
    hy = pd.to_numeric(core["HY020"], errors="coerce").astype("float64")
    core["ST_NOTO"] = st.isin([1, 2, 3])
    if not esiti:
        ultimo = core["YEAR"] == core["RELEASE"]
        hy = hy.where(~ultimo)
        st = st.where(~ultimo)
    core["HY020"] = hy
    core["STATUS3"] = st
    return core


def terne(core):
    rel = core["RELEASE"]
    chiavi = ["RELEASE", "PID"]
    a = core[core["YEAR"] == rel - 2][chiavi + ["YEAR", "PB100", "PB140", "RB080", "STATUS3", "HS060"]]
    b = core[core["YEAR"] == rel - 1][chiavi + ["HY020", "STATUS3", "PB100", "PB110"]]
    c = core[core["YEAR"] == rel][chiavi + ["HY020", "STATUS3", "HY_NOTO", "ST_NOTO", "RB063", "PB100", "PB110"]]
    b = b.rename(columns={k: k + "_1" for k in b.columns if k not in chiavi})
    c = c.rename(columns={k: k + "_2" for k in c.columns if k not in chiavi})
    p = a.merge(b, on=chiavi).merge(c, on=chiavi)
    y = num(p["YEAR"])
    born = num(p["PB140"])
    born = np.where(np.isfinite(born), born, num(p["RB080"]))
    m1, m2 = num(p["PB100_1"]), num(p["PB100_2"])
    y1, y2 = num(p["PB110_1"]), num(p["PB110_2"])
    y1 = np.where(np.isfinite(y1), y1, y + 1)
    y2 = np.where(np.isfinite(y2), y2, y + 2)
    return pd.DataFrame({
        "release": p["RELEASE"].to_numpy(),
        "pid": p["PID"].to_numpy(),
        "t": y.astype(int),
        "eta": y - born,
        "s0": num(p["STATUS3"]),
        "g": group(num(p["HS060"])),
        "m0": num(p["PB100"]),
        "reddito1": num(p["HY020_1"]),
        "s1": num(p["STATUS3_1"]),
        "reddito2": num(p["HY020_2"]),
        "s2": num(p["STATUS3_2"]),
        "reddito2_noto": p["HY_NOTO_2"].to_numpy().astype(bool),
        "s2_noto": p["ST_NOTO_2"].to_numpy().astype(bool),
        "m1": m1,
        "m2": m2,
        "dist12": 12 * (y2 - y1) + m2 - m1,
        "w": np.nan_to_num(num(p["RB063_2"])),
    })


def passi(t, x):
    return [
        ("terne di interviste nello stesso rilascio", pd.Series(True, index=t.index)),
        ("eta' fra 18 e 64 anni all'intervista t", t["eta"].between(18, 64)),
        ("occupato o disoccupato all'intervista t", t["s0"].isin([1, 2])),
        ("liquidita' nota all'intervista t", t["g"] >= 0),
        ("mese dell'intervista t noto", t["m0"].between(1, 12)),
        ("reddito positivo all'intervista t+1", t["reddito1"] > 0),
        ("reddito noto all'intervista t+2", t["reddito2_noto"]),
        ("peso RB063 positivo", t["w"] > 0),
        ("redditi aggregati disponibili", t["t"].map(x).notna()),
    ]


def campione(t, x):
    keep = pd.Series(True, index=t.index)
    righe = []
    for nome, cond in passi(t, x):
        keep &= cond
        righe.append((nome, int(keep.sum())))
    return keep, righe


def fasce(s):
    bassa = np.zeros(len(s), dtype=bool)
    r, w, anno = s["reddito1"].to_numpy(), s["w"].to_numpy(), s["t"].to_numpy()
    for a in np.unique(anno):
        i = np.where(anno == a)[0]
        o = i[np.argsort(r[i], kind="stable")]
        cum = np.cumsum(w[o]) / w[o].sum()
        taglio = r[o][np.searchsorted(cum, 1.0 / 3.0)]
        bassa[i] = r[i] <= taglio
    return bassa


def celle(s):
    return np.where(s["g"].to_numpy() == 1, np.where(s["bassa"].to_numpy(), "senza_bassa", "senza_alta"), np.where(s["bassa"].to_numpy(), "con_bassa", "con_alta"))


def kish(w):
    w = np.asarray(w, dtype=float)
    return float(w.sum() ** 2 / np.sum(w ** 2)) if len(w) else 0.0


def prepara(core, x):
    t = terne(core)
    keep, righe = campione(t, x)
    s = t[keep].copy()
    s["x"] = s["t"].map(x)
    s["bassa"] = fasce(s)
    s["cella"] = celle(s)
    return t, s, righe


def conteggi(args):
    x = crescita(args.aggregati)
    core = carica(args.core, esiti=False)
    t, s, righe = prepara(core, x)
    print("Valori d'esito in memoria: reddito all'intervista t+2 %d, stato all'intervista t+2 %d" % (int(t["reddito2"].notna().sum()), int(t["s2"].notna().sum())))
    print("Selezione del campione, numero di terne")
    for nome, n in righe:
        print("  %-45s %8d" % (nome, n))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    w = s["w"].to_numpy()
    tot = pd.DataFrame(index=CELLE)
    tot["terne"] = s.groupby("cella").size().reindex(CELLE)
    tot["quota_ponderata"] = s.groupby("cella")["w"].sum().reindex(CELLE) / w.sum()
    gruppo = pd.Series({c: c.split("_")[0] for c in CELLE})
    tot["quota_nel_gruppo"] = tot["quota_ponderata"] / tot["quota_ponderata"].groupby(gruppo).transform("sum")
    tot["numerosita_effettiva"] = pd.Series({c: kish(s.loc[s["cella"] == c, "w"]) for c in CELLE})
    tot["quota_effettiva"] = tot["numerosita_effettiva"] / tot["numerosita_effettiva"].sum()
    for v in SCENARI:
        tot["errore_scenario_%.2f" % v] = v * np.sqrt(0.25 / tot["quota_effettiva"])
    print("Celle, tutti gli anni")
    print(tot.round(4).to_string())
    print("Terne nel campione: %d | anni t: %d-%d, %d anni | numerosita' effettiva dell'intero campione %.0f | somma delle quattro celle %.0f" % (
        len(s), s["t"].min(), s["t"].max(), s["t"].nunique(), kish(w), tot["numerosita_effettiva"].sum()))
    print("Quota ponderata della fascia bassa: tutti %.4f | senza liquidita' %.4f | con liquidita' %.4f | quota ponderata senza liquidita' %.4f" % (
        float(np.sum(w * s["bassa"]) / w.sum()),
        float(np.sum(w[s["g"] == 1] * s.loc[s["g"] == 1, "bassa"]) / w[s["g"] == 1].sum()),
        float(np.sum(w[s["g"] == 0] * s.loc[s["g"] == 0, "bassa"]) / w[s["g"] == 0].sum()),
        float(w[s["g"] == 1].sum() / w.sum())))
    n = s.groupby(["t", "cella"]).size().unstack("cella", fill_value=0).reindex(columns=CELLE)
    sw = s.groupby(["t", "cella"])["w"].sum().unstack("cella", fill_value=0.0).reindex(columns=CELLE)
    q = sw.div(sw.sum(axis=1), axis=0)
    k = s.groupby(["t", "cella"])["w"].apply(kish).unstack("cella", fill_value=0.0).reindex(columns=CELLE)
    per_anno = pd.concat([n.add_prefix("terne_"), q.add_prefix("quota_").round(4), k.add_prefix("effettiva_").round(1)], axis=1)
    per_anno.insert(0, "crescita_aggregata", x.reindex(per_anno.index).round(3))
    per_anno.insert(1, "terne", n.sum(axis=1))
    print("Per anno t")
    print(per_anno.to_string())
    print("Minimo di terne per cella e anno: %d | minimo della numerosita' effettiva per cella e anno: %.1f" % (int(n.to_numpy().min()), float(k.to_numpy().min())))
    xa = x.reindex(sorted(s["t"].unique()))
    senza = xa[~xa.index.isin([2019, 2020])]
    print("Crescita dei redditi da lavoro reali fra l'anno t e l'anno t+1, punti percentuali: media %.3f, deviazione standard %.3f, somma dei quadrati degli scarti %.2f, minimo %.3f (t=%d), massimo %.3f (t=%d)" % (
        xa.mean(), xa.std(ddof=1), float(np.sum((xa - xa.mean()) ** 2)), xa.min(), int(xa.idxmin()), xa.max(), int(xa.idxmax())))
    print("Senza t=2019 e t=2020: deviazione standard %.3f, somma dei quadrati degli scarti %.2f, anni %d" % (senza.std(ddof=1), float(np.sum((senza - senza.mean()) ** 2)), len(senza)))
    volte = s.groupby("pid").size()
    print("Persone distinte: %d | con due terne: %d | terne di persone con due terne: %d (%.1f%%)" % (
        len(volte), int((volte == 2).sum()), int(volte[volte >= 2].sum()), 100.0 * float(volte[volte >= 2].sum()) / len(s)))
    lav = s[(s["s1"] == 1) & s["m1"].between(1, 12) & s["m2"].between(1, 12) & s["dist12"].between(10, 14) & s["s2_noto"]]
    print("Esito secondario sulla perdita del lavoro: occupati all'intervista t+1, mesi noti, distanza 10-14 mesi, stato noto all'intervista t+2: %d terne | per cella %s" % (
        len(lav), lav.groupby("cella").size().reindex(CELLE).to_dict()))
    os.makedirs(args.out, exist_ok=True)
    per_anno.to_csv(os.path.join(args.tabelle, "conteggi_spec3.csv"))
    tot.to_csv(os.path.join(args.tabelle, "celle_spec3.csv"))
    s[["release", "pid", "t", "g", "bassa", "cella", "w", "x", "m0", "s0", "eta"]].to_parquet(os.path.join(args.out, "scheletro_spec3.parquet"), index=False)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="comando", required=True)
    a = sub.add_parser("conteggi")
    a.add_argument("--core", required=True)
    a.add_argument("--aggregati", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--tabelle", default=".")
    args = ap.parse_args()
    conteggi(args)


if __name__ == "__main__":
    main()
