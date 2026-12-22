import argparse
import json
import os

import numpy as np
import pandas as pd

CAL = ["CAL3_" + m for m in "ABCDEFGHIJKL"]
COLS = ["RELEASE", "YEAR", "PID", "PB100", "PB110", "PB140", "RB080", "STATUS3", "HS060", "HY020", "RB060", "RB062", "RB063"]
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


def num(s):
    return pd.to_numeric(s, errors="coerce").astype("float64").to_numpy()


def group(h):
    return np.where(h == 2, 1, np.where(h == 1, 0, -1))


def quarters(path):
    a = pd.read_csv(path, dtype={"per": str})
    per = pd.PeriodIndex(a["per"], freq="M")
    a["qi"] = per.year * 4 + per.quarter - 1
    q = a.groupby("qi").agg(d1=("d1", "first"), hicp=("hicp", "mean"), u=("u", "mean"), n=("u", "size"))
    q = q[q["n"] == 3].copy()
    q["logw"] = 100.0 * np.log(q["d1"] / q["hicp"])
    return q


def build_pairs(core, q):
    o = core[core["YEAR"] == core["RELEASE"] - 1]
    d = core[core["YEAR"] == core["RELEASE"]][["RELEASE", "PID", "STATUS3", "PB100", "PB110", "RB062", "RB060"]]
    b = core[core["YEAR"] == core["RELEASE"] - 2][["RELEASE", "PID", "HS060"]]
    p = o.merge(d, on=["RELEASE", "PID"], suffixes=("", "_1")).merge(b, on=["RELEASE", "PID"], how="left", suffixes=("", "_P"))
    y = num(p["YEAR"])
    born = num(p["PB140"])
    born = np.where(np.isfinite(born), born, num(p["RB080"]))
    m0, m1 = num(p["PB100"]), num(p["PB100_1"])
    y0, y1 = num(p["PB110"]), num(p["PB110_1"])
    y0 = np.where(np.isfinite(y0), y0, y)
    y1 = np.where(np.isfinite(y1), y1, y + 1)
    w2, w0 = np.nan_to_num(num(p["RB062_1"])), np.nan_to_num(num(p["RB060_1"]))
    t = pd.DataFrame({
        "release": p["RELEASE"].to_numpy(),
        "pid": p["PID"].to_numpy(),
        "y": y.astype(int),
        "age": y - born,
        "s0": num(p["STATUS3"]),
        "s1": num(p["STATUS3_1"]),
        "g": group(num(p["HS060"])),
        "gp": group(num(p["HS060_P"])),
        "m0": m0,
        "m1": m1,
        "dist": 12 * (y1 - y0) + m1 - m0,
        "q0": y0 * 4 + np.ceil(m0 / 3) - 1,
        "q1": y1 * 4 + np.ceil(m1 / 3) - 1,
        "w": np.where(w2 > 0, w2, np.where(w0 > 0, w0, np.nan)),
        "weight_rb062": w2 > 0,
        "hy020": num(p["HY020"]),
    })
    lw, u = q["logw"], q["u"]
    t["dW"] = t["q1"].map(lw) - t["q0"].map(lw)
    t["dU"] = t["q1"].map(u) - t["q0"].map(u)
    for j in (1, 2, 3):
        t["lag%d" % j] = (t["q0"] - (j - 1)).map(lw) - (t["q0"] - j).map(lw)
    return t


def build_calendar(core, span):
    rel = core["RELEASE"]
    p = core[core["YEAR"] == rel - span].drop(columns=CAL)
    for j in range(1, span + 1):
        d = core[core["YEAR"] == rel - span + j][["RELEASE", "PID"] + CAL]
        p = p.merge(d.rename(columns={c: "%s_%d" % (c, j) for c in CAL}), on=["RELEASE", "PID"])
    last = core[core["YEAR"] == rel][["RELEASE", "PID", "RB060", "RB062", "RB063"]]
    p = p.merge(last.rename(columns={c: c + "_W" for c in ("RB060", "RB062", "RB063")}), on=["RELEASE", "PID"])
    b = core[core["YEAR"] == rel - span - 1][["RELEASE", "PID", "HS060"]].rename(columns={"HS060": "HS060_P"})
    p = p.merge(b, on=["RELEASE", "PID"], how="left")
    y = num(p["YEAR"])
    born = num(p["PB140"])
    born = np.where(np.isfinite(born), born, num(p["RB080"]))
    w0, w2, w3 = (np.nan_to_num(num(p[c + "_W"])) for c in ("RB060", "RB062", "RB063"))
    w = np.where(w2 > 0, w2, w0)
    if span == 2:
        w = np.where(w3 > 0, w3, w)
    t = pd.DataFrame({
        "release": p["RELEASE"].to_numpy(),
        "pid": p["PID"].to_numpy(),
        "y": y.astype(int),
        "age": y - born,
        "m0": num(p["PB100"]),
        "g": group(num(p["HS060"])),
        "gp": group(num(p["HS060_P"])),
        "w": w,
    })
    for j in range(1, span + 1):
        for i, c in enumerate(CAL):
            t["c%d" % (12 * (j - 1) + i + 1)] = num(p["%s_%d" % (c, j)])
    return t[t["age"].between(18, 64) & t["m0"].between(1, 12) & (t["w"] > 0)].reset_index(drop=True)


def steps(t):
    return [
        ("pairs of interviews in the same release", pd.Series(True, index=t.index)),
        ("age between 18 and 64 at the origin", t["age"].between(18, 64)),
        ("known liquidity at the origin", t["g"] >= 0),
        ("employed or unemployed at the origin", t["s0"].isin([1, 2])),
        ("known status at the second interview", t["s1"].isin([1, 2, 3])),
        ("known months of the two interviews", t["m0"].between(1, 12) & t["m1"].between(1, 12)),
        ("distance between 10 and 14 months", t["dist"].between(10, 14)),
        ("valid weight", t["w"] > 0),
        ("aggregate income available", t[["dW", "dU", "lag1", "lag2", "lag3"]].notna().all(axis=1)),
    ]


def terciles(t):
    k = t.groupby(["y", "s0"])["hy020"]
    r, n = k.rank(method="first"), k.transform("count")
    return np.where(t["hy020"].notna(), np.minimum(np.floor(3 * (r - 1) / n), 2), np.nan)


def cal_cells(c, h, kmax, frm, to):
    y, m0, g, gp, w = (c[k].to_numpy() for k in ("y", "m0", "g", "gp", "w"))
    S = c[["c%d" % j for j in range(1, kmax + h + 1)]].to_numpy()
    rows = []
    for k in range(1, kmax + 1):
        cls = np.where(k > m0, g, gp)
        s0, s1 = S[:, k - 1], S[:, k - 1 + h]
        ok = (cls >= 0) & (s0 == frm) & np.isin(s1, [1, 2, 3])
        rows.append(pd.DataFrame({"y": y[ok], "k": k, "cls": cls[ok], "w": w[ok], "e": (s1[ok] == to).astype(float)}))
    return pd.concat(rows, ignore_index=True)


def panel(args):
    q = quarters(args.aggregates)
    core = pd.read_parquet(args.core, columns=COLS + CAL)
    t = build_pairs(core, q)
    keep = pd.Series(True, index=t.index)
    print("Sample selection, number of pairs")
    for name, cond in steps(t):
        keep &= cond
        print("  %-45s %8d" % (name, int(keep.sum())))
    t["sample"] = keep
    s = t[keep].copy()
    s["tercile"] = terciles(s)
    t["tercile"] = np.nan
    t.loc[keep, "tercile"] = s["tercile"]
    s["status"] = np.where(s["s0"] == 1, "employed", "unemployed")
    s["group"] = np.where(s["g"] == 1, "without", "with")
    by = s.groupby(["y", "status", "group"]).size().unstack(["status", "group"], fill_value=0)
    by.columns = ["%s_%s" % c for c in by.columns]
    by = by[["employed_with", "employed_without", "unemployed_with", "unemployed_without"]]
    s["same_quarter"] = (s["q1"] - s["q0"]) == 4
    s["liquidity_year_before"] = s["gp"] >= 0
    s["income_known"] = s["hy020"].notna()
    extra = s.groupby("y")[["m0", "same_quarter", "liquidity_year_before", "weight_rb062", "income_known", "dW", "dU"]].mean()
    by = by.join(extra.rename(columns={"m0": "mean_month"}).round(3))
    os.makedirs(args.out, exist_ok=True)
    by.to_csv(os.path.join(args.out, "counts_spec2.csv"))
    t.to_parquet(os.path.join(args.out, "pairs_spec2.parquet"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("By year of origin")
    print(by.to_string())
    employed, unemployed = s[s["s0"] == 1], s[s["s0"] == 2]
    print("Totals: employed at the origin %d (with %d, without %d) | unemployed at the origin %d (with %d, without %d)" % (
        len(employed), int((employed["g"] == 0).sum()), int((employed["g"] == 1).sum()), len(unemployed), int((unemployed["g"] == 0).sum()), int((unemployed["g"] == 1).sum())))
    print("Years of origin: %d-%d, %d years | interviews in the same quarter %.3f | known liquidity one year before %.3f | weight RB062 %.3f | known household income %.3f" % (
        s["y"].min(), s["y"].max(), s["y"].nunique(), float(s["same_quarter"].mean()), float(s["liquidity_year_before"].mean()), float(s["weight_rb062"].mean()), float(s["income_known"].mean())))
    print("Income terciles, employed at the origin: %s" % employed.groupby(["tercile", "group"]).size().unstack(fill_value=0).to_dict("index"))
    print("Events in all, without distinction of group and year: job losses %d, job findings %d" % (
        int((employed["s1"] == 2).sum()), int((unemployed["s1"] == 1).sum())))
    for span, name, h, kmax in ((1, "calendar_pairs.parquet", 3, 9), (2, "calendar_sequences.parquet", 12, 12)):
        c = build_calendar(core, span)
        c.to_parquet(os.path.join(args.out, name), index=False)
        n = {lab: cal_cells(c, h, kmax, frm, 3 - frm).groupby("cls").size().to_dict() for lab, frm in (("employed", 1), ("unemployed", 2))}
        print("Calendar, %s: %d person-years, years %d-%d | person-months at %d months by group (0 with, 1 without): %s" % (
            "pairs" if span == 1 else "sequences", len(c), c["y"].min(), c["y"].max(), h, n))


def csum(M, codes, G):
    out = np.zeros((G, M.shape[1]))
    np.add.at(out, codes, M)
    return out


def levels(e, w, cls, cl):
    codes = pd.factorize(cl)[0]
    G = codes.max() + 1
    p, infl = [], []
    for j in (0, 1):
        m = cls == j
        a = np.bincount(codes[m], weights=(w * e)[m], minlength=G)
        b = np.bincount(codes[m], weights=w[m], minlength=G)
        p.append(a.sum() / b.sum())
        infl.append((a - p[j] * b) / b.sum())
    f = G / (G - 1.0)
    r = p[1] / p[0]
    ir = r * (infl[1] / p[1] - infl[0] / p[0])
    return {"with": 100 * p[0], "without": 100 * p[1], "se_with": 100 * float(np.sqrt(f * np.sum(infl[0] ** 2))), "se_without": 100 * float(np.sqrt(f * np.sum(infl[1] ** 2))),
            "ratio": r, "se_ratio": float(np.sqrt(f * np.sum(ir ** 2))), "n_with": int((cls == 0).sum()), "n_without": int((cls == 1).sum())}


def cluster_v(X, r, w, cl, A):
    codes = pd.factorize(cl)[0]
    G = codes.max() + 1
    S = csum(X * (w * r)[:, None], codes, G)
    N, K = X.shape
    return A @ (S.T @ S) @ A * (G / (G - 1.0)) * ((N - 1.0) / (N - K))


def wls(X, y, w, cl):
    XtW = X.T * w
    A = np.linalg.inv(XtW @ X)
    b = A @ (XtW @ y)
    return b, cluster_v(X, y - X @ b, w, cl, A), A


def ppml(X, y, w, cl):
    b = np.zeros(X.shape[1])
    for j in (0, 1):
        m = X[:, j] == 1
        b[j] = np.log(np.sum(w[m] * y[m]) / np.sum(w[m]))
    for _ in range(200):
        mu = np.exp(X @ b)
        step = np.linalg.solve((X.T * (w * mu)) @ X, X.T @ (w * (y - mu)))
        b = b + step
        if np.max(np.abs(step)) < 1e-10:
            break
    mu = np.exp(X @ b)
    return b, cluster_v(X, y - mu, w, cl, np.linalg.inv((X.T * (w * mu)) @ X))


def wild(X, Xr, y, w, cl, c, A, rng, B):
    codes = pd.factorize(cl)[0]
    G = codes.max() + 1
    N, K = X.shape
    fac = (G / (G - 1.0)) * ((N - 1.0) / (N - K))
    b = A @ ((X.T * w) @ y)
    S = csum(X * (w * (y - X @ b))[:, None], codes, G)
    t0 = (c @ b) / np.sqrt(c @ A @ (S.T @ S) @ A @ c * fac)
    fr = Xr @ np.linalg.solve((Xr.T * w) @ Xr, (Xr.T * w) @ y)
    F, E = csum(X * (w * fr)[:, None], codes, G), csum(X * (w * (y - fr))[:, None], codes, G)
    Q = np.stack([(X[codes == j].T * w[codes == j]) @ X[codes == j] for j in range(G)])
    hits = 0
    for _ in range(B):
        a = F + WEBB[rng.integers(0, 6, G)][:, None] * E
        bb = A @ a.sum(0)
        S = a - Q @ bb
        hits += int(abs((c @ bb) / np.sqrt(c @ A @ (S.T @ S) @ A @ c * fac)) >= abs(t0))
    return hits / B


def equation(d, to, xcol="dW", gcol="g", lags=False, by_tercile=False, weighted=True, rng=None, B=999):
    d = d[d[gcol] >= 0]
    if by_tercile:
        d = d[d["tercile"].notna()]
    y = (d["s1"].to_numpy() == to).astype(float)
    g, x, m0, cl = d[gcol].to_numpy(), d[xcol].to_numpy(), d["m0"].to_numpy(), d["y"].to_numpy()
    w = d["w"].to_numpy() if weighted else np.ones(len(d))
    months = [m for m in np.unique(m0) if m != 5 and (m0 == m).sum() >= 200]
    cols = [g == 0, g == 1] + [m0 == m for m in months]
    if lags:
        cols += [d["lag%d" % j].to_numpy() for j in (1, 2, 3)]
    if by_tercile:
        t = d["tercile"].to_numpy()
        cols += [t == 1, t == 2, x * (t == 1), x * (t == 2)]
    base = np.column_stack(cols).astype(float)
    X = np.column_stack([base, x * (g == 0), x * (g == 1)])
    K = X.shape[1]
    lev = levels(y, w, g, cl)
    rho = lev["ratio"]
    c1, c2 = np.zeros(K), np.zeros(K)
    c1[-1], c1[-2] = 1.0, -1.0
    c2[-1], c2[-2] = 1.0, -rho
    b, V, A = wls(X, y, w, cl)
    se = lambda c, M: float(np.sqrt(c @ M @ c))
    out = {"levels": lev, "years": int(len(np.unique(cl))), "n": int(len(d)),
           "psi_with": 100 * b[-2], "psi_without": 100 * b[-1], "se_with": 100 * float(np.sqrt(V[-2, -2])), "se_without": 100 * float(np.sqrt(V[-1, -1])),
           "cyclicality_ratio": float(b[-1] / b[-2]),
           "points": 100 * float(c1 @ b), "se_points": 100 * se(c1, V), "t_points": float(c1 @ b) / se(c1, V),
           "prop": 100 * float(c2 @ b), "se_prop": 100 * se(c2, V), "t_prop": float(c2 @ b) / se(c2, V)}
    if rng is not None:
        out["p_points"] = wild(X, np.column_stack([base, x]), y, w, cl, c1, A, rng, B)
        out["p_prop"] = wild(X, np.column_stack([base, x * ((g == 0) + rho * (g == 1))]), y, w, cl, c2, A, rng, B)
    bp, Vp = ppml(X, y, w, cl)
    out.update({"eta_with": 100 * bp[-2], "eta_without": 100 * bp[-1], "se_eta_with": 100 * float(np.sqrt(Vp[-2, -2])), "se_eta_without": 100 * float(np.sqrt(Vp[-1, -1])),
                "eta_diff": 100 * float(c1 @ bp), "se_eta_diff": 100 * se(c1, Vp), "t_eta_diff": float(c1 @ bp) / se(c1, Vp)})
    return out


def ts_reg(Y, X, t, L):
    Binv = np.linalg.inv(X.T @ X)
    Bh = Binv @ (X.T @ Y)
    E = Y - X @ Bh
    t0 = t.min()
    se = []
    for j in range(Y.shape[1]):
        Fm = np.zeros((t.max() - t0 + 1, X.shape[1]))
        Fm[t - t0] = X * E[:, [j]]
        Sm = Fm.T @ Fm
        for l in range(1, L + 1):
            Gm = Fm[l:].T @ Fm[:-l]
            Sm += (1 - l / (L + 1.0)) * (Gm + Gm.T)
        V = Binv @ Sm @ Binv * (Y.shape[0] / (Y.shape[0] - X.shape[1]))
        se.append(float(np.sqrt(V[-1, -1])))
    return Bh[-1], se


def series(t, q, h, kmax, L=18, nmin=30):
    t = t.assign(we=t["w"] * t["e"])
    c = t.groupby(["y", "k", "cls"]).agg(n=("e", "size"), sw=("w", "sum"), swe=("we", "sum")).unstack("cls")
    c = c[(c["n"][0] >= nmin) & (c["n"][1] >= nmin)]
    y, k = c.index.get_level_values("y").to_numpy(), c.index.get_level_values("k").to_numpy()
    q0 = y * 4 + (k - 1) // 3
    q1 = y * 4 + (k + 2) // 3 if h == 3 else (y + 1) * 4 + (k - 1) // 3
    x = pd.Series(q1).map(q["logw"]).to_numpy() - pd.Series(q0).map(q["logw"]).to_numpy()
    ok = np.isfinite(x)
    TR = 100 * (c["swe"] / c["sw"]).to_numpy()[ok]
    y, k, x = y[ok], k[ok], x[ok]
    X = np.column_stack([np.ones(len(x))] + [k == m for m in range(2, kmax + 1)] + [x]).astype(float)
    Y = np.column_stack([TR[:, 0], TR[:, 1], TR[:, 1] - TR[:, 0]])
    b, se = ts_reg(Y, X, y * 12 + k - 1, L)
    lev = levels(t["e"].to_numpy(), t["w"].to_numpy(), t["cls"].to_numpy(), t["y"].to_numpy())
    return {"levels": lev, "months": int(len(x)), "psi_with": float(b[0]), "psi_without": float(b[1]), "se_with": se[0], "se_without": se[1],
            "points": float(b[2]), "se_points": se[2], "t_points": float(b[2]) / se[2], "cyclicality_ratio": float(b[1] / b[0])}


def fake(s, cals, seed):
    rng = np.random.default_rng(seed)
    g, x = s["g"].to_numpy(), s["dW"].to_numpy()
    pl = np.clip(np.where(g == 1, 0.11, 0.05) + np.where(g == 1, -1.13, -0.28) * x / 100, 0.001, 0.9)
    pf = np.clip(np.where(g == 1, 0.35, 0.44) + 1.2 * x / 100, 0.001, 0.9)
    u = rng.random(len(s))
    s["s1"] = np.where(s["s0"] == 1, np.where(u < pl, 2.0, 1.0), np.where(u < pf, 1.0, 2.0))
    for c in cals:
        gg = np.where(c["g"].to_numpy() == 1, 1, 0)
        sh, fh = np.array([0.0065, 0.0132])[gg], np.array([0.0527, 0.0432])[gg]
        st = np.where(rng.random(len(c)) < sh / (sh + fh), 2.0, 1.0)
        for j in range(1, len([k for k in c.columns if k[0] == "c" and k[1:].isdigit()]) + 1):
            c["c%d" % j] = st
            st = np.where(rng.random(len(c)) < np.where(st == 1, sh, fh), 3.0 - st, st)


def line(name, r):
    lev = r["levels"]
    txt = "%-34s n %7d | levels %6.2f %6.2f (ratio %.2f) | psi %7.3f (%.3f) %7.3f (%.3f) | points %7.3f (%.3f) t %6.2f" % (
        name, r.get("n", r.get("months", 0)), lev["with"], lev["without"], lev["ratio"], r["psi_with"], r["se_with"], r["psi_without"], r["se_without"], r["points"], r["se_points"], r["t_points"])
    if "prop" in r:
        txt += " | prop %7.3f (%.3f) t %6.2f | eta %7.2f (%.2f) %7.2f (%.2f) diff %6.2f (%.2f) t %6.2f" % (
            r["prop"], r["se_prop"], r["t_prop"], r["eta_with"], r["se_eta_with"], r["eta_without"], r["se_eta_without"], r["eta_diff"], r["se_eta_diff"], r["t_eta_diff"])
    if "p_points" in r:
        txt += " | wild p: points %.3f, prop %.3f" % (r["p_points"], r["p_prop"])
    print(txt)


def estimate(args):
    q = quarters(args.aggregates)
    s = pd.read_parquet(os.path.join(args.out, "pairs_spec2.parquet"))
    s = s[s["sample"]].copy()
    c1 = pd.read_parquet(os.path.join(args.out, "calendar_pairs.parquet"))
    c2 = pd.read_parquet(os.path.join(args.out, "calendar_sequences.parquet"))
    if args.simulated is not None:
        fake(s, (c1, c2), args.simulated)
        print("RUN ON SIMULATED OUTCOMES, seed %d: no true outcome enters the calculations" % args.simulated)
    rng = np.random.default_rng(args.seed)
    sides = (("jobloss", 1, 2), ("jobfinding", 2, 1))
    R = {"seed": args.seed, "draws": args.B, "simulated": args.simulated}
    for name, frm, to in sides:
        R[name] = equation(s[s["s0"] == frm], to, rng=rng, B=args.B)
    R["levels_3_months"] = {}
    for name, frm, to in sides:
        t = cal_cells(c1, 3, 9, frm, to)
        R["levels_3_months"][name] = levels(t["e"].to_numpy(), t["w"].to_numpy(), t["cls"].to_numpy(), t["y"].to_numpy())
    variants = {
        "income terciles": lambda d, to: equation(d, to, by_tercile=True),
        "three lags": lambda d, to: equation(d, to, lags=True),
        "unemployment": lambda d, to: equation(d, to, xcol="dU"),
        "liquidity one year before": lambda d, to: equation(d, to, gcol="gp"),
        "2004-2013": lambda d, to: equation(d[d["y"] <= 2013], to),
        "2014-2024": lambda d, to: equation(d[d["y"] >= 2014], to),
        "without 2020 and 2021": lambda d, to: equation(d[~d["y"].isin([2019, 2020, 2021])], to),
        "unweighted": lambda d, to: equation(d, to, weighted=False),
    }
    R["checks"] = {}
    for vname, fn in variants.items():
        R["checks"][vname] = {name: fn(s[s["s0"] == frm], to) for name, frm, to in sides}
    for vname, c, h, kmax in (("12-month calendar", c2, 12, 12), ("3-month calendar", c1, 3, 9)):
        R["checks"][vname] = {name: series(cal_cells(c, h, kmax, frm, to), q, h, kmax) for name, frm, to in sides}
    for name, _, _ in sides:
        print("=== %s ===" % name.upper())
        line("main", R[name])
        lv = R["levels_3_months"][name]
        print("%-34s with %.2f (%.2f) | without %.2f (%.2f) | ratio %.2f (%.2f) | person-months %d and %d" % (
            "3-month levels from the calendar", lv["with"], lv["se_with"], lv["without"], lv["se_without"], lv["ratio"], lv["se_ratio"], lv["n_with"], lv["n_without"]))
        for vname in R["checks"]:
            line(vname, R["checks"][vname][name])
    tag = "simulated" if args.simulated is not None else "spec2"
    json.dump(R, open(os.path.join(args.out, "results_%s.json" % tag), "w"), indent=1, default=float)
    rows = []
    for name, _, _ in sides:
        for vname, r in [("main", R[name])] + [(v, R["checks"][v][name]) for v in R["checks"]]:
            rows.append({"outcome": name, "estimate": vname, **{k: v for k, v in r.items() if k != "levels"}, **{"level_" + k: v for k, v in r["levels"].items()}})
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "results_%s.csv" % tag), index=False)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    a = sub.add_parser("panel")
    a.add_argument("--core", required=True)
    a.add_argument("--aggregates", required=True)
    a.add_argument("--out", required=True)
    b = sub.add_parser("estimate")
    b.add_argument("--aggregates", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--seed", type=int, default=20261218)
    b.add_argument("--B", type=int, default=999)
    b.add_argument("--simulated", type=int, default=None)
    args = ap.parse_args()
    if args.command == "panel":
        panel(args)
    else:
        estimate(args)


if __name__ == "__main__":
    main()
