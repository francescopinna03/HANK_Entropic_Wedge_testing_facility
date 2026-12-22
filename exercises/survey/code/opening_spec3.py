import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.linalg import expm_frechet, logm

import panel_spec3 as p3
from panel_spec2 import wild, wls

CELLS = p3.CELLS
EXPECTED = {"sequences": 142855, "without_low": 23776, "without_high": 20859, "with_low": 22020, "with_high": 76200}
CONFIG = (("liquid", 480, 64), ("total", 480, 64), ("liquid", 120, 40), ("total", 120, 40))
RADII = (1.0, 2.0, 3.0)
CONTRASTS = {"bands_without": (1.0, -1.0, 0.0, 0.0), "bands_with": (0.0, 0.0, 1.0, -1.0), "liquidity_low": (1.0, 0.0, -1.0, 0.0), "liquidity_high": (0.0, 1.0, 0.0, -1.0)}
OUTCOMES = ("fall", "rise", "mean", "fall_abs", "between", "rise_abs", "between_rise", "jobloss")
NZ = 7


def quantile(v, w, q):
    o = np.argsort(v, kind="stable")
    cum = np.cumsum(w[o]) / w[o].sum()
    return float(v[o][min(int(np.searchsorted(cum, q)), len(v) - 1)])


def unemployment(path):
    a = pd.read_csv(path, dtype={"per": str})
    year = pd.PeriodIndex(a["per"], freq="M").year
    y = a.groupby(year)["u"].agg(["mean", "size"])
    y = y[y["size"] == 12]["mean"]
    return pd.Series(y.reindex(y.index + 1).to_numpy() - y.to_numpy(), index=y.index, name="du").dropna()


def add_variables(core, s):
    rel = core["RELEASE"]
    a = core[core["YEAR"] == rel - 2][["RELEASE", "PID", "HY020"]].rename(columns={"RELEASE": "release", "PID": "pid", "HY020": "income0"})
    b = core[core["YEAR"] == rel - 1][["RELEASE", "PID", "HS060"]].rename(columns={"RELEASE": "release", "PID": "pid", "HS060": "hs1"})
    n = len(s)
    s = s.merge(a, on=["release", "pid"], how="left").merge(b, on=["release", "pid"], how="left")
    if len(s) != n:
        raise SystemExit("Keys not unique in the additional variables")
    s["income0"] = p3.num(s["income0"])
    s["g1"] = p3.group(p3.num(s["hs1"]))
    return s.drop(columns="hs1")


def band(s, col, q):
    low = np.zeros(len(s), dtype=bool)
    r, w, year = s[col].to_numpy(), s["w"].to_numpy(), s["t"].to_numpy()
    for a in np.unique(year):
        i = np.where(year == a)[0]
        low[i] = r[i] <= quantile(r[i], w[i], q)
    return low


def cell_names(g, low):
    return np.where(g == 1, np.where(low, "without_low", "without_high"), np.where(low, "with_low", "with_high"))


def simulate(s, seed):
    rng = np.random.default_rng(seed)
    c, x = s["cell"].to_numpy(), s["x"].to_numpy()
    el = pd.Series({"without_low": 0.6, "without_high": 1.4, "with_low": 0.8, "with_high": 1.0})[c].to_numpy()
    sd = pd.Series({"without_low": 0.35, "without_high": 0.25, "with_low": 0.30, "with_high": 0.20})[c].to_numpy()
    r2 = s["income1"].to_numpy() * np.exp(0.02 + el * x / 100.0 + sd * rng.standard_normal(len(s)))
    u = rng.random(len(s))
    s["income2"] = np.where(u < 0.004, 0.0, np.where(u < 0.005, -500.0, r2))
    pl = np.clip(np.where(s["g"].to_numpy() == 1, 0.11, 0.05) - 0.5 * x / 100.0, 0.001, 0.9)
    v = rng.random(len(s))
    s["s2"] = np.where(s["s1"].to_numpy() == 1, np.where(v < pl, 2.0, 1.0), np.where(v < 0.4, 1.0, np.where(v < 0.8, 2.0, 3.0)))


def outcomes(s):
    r1, r2, w, year = (s[k].to_numpy() for k in ("income1", "income2", "w", "t"))
    if not (np.isfinite(r2).all() and (r1 > 0).all()):
        raise SystemExit("Missing incomes in the sample")
    rho = r2 / r1
    factor, log_change, bounds = np.empty(len(s)), np.empty(len(s)), {}
    for a in np.unique(year):
        i = year == a
        factor[i] = np.sum(w[i] * r2[i]) / np.sum(w[i] * r1[i])
        z = rho[i] / factor[i]
        lower_tail = [(q, quantile(z, w[i], q / 100.0)) for q in range(2, 11)]
        q0, lo = next((q, v) for q, v in lower_tail if v > 0)
        hi = quantile(z, w[i], 0.98)
        log_change[i] = 100.0 * np.log(np.clip(z, lo, hi))
        bounds[int(a)] = {"factor": float(factor[i][0]), "lower_percentile": q0, "lower_bound": lo, "upper_bound": hi, "non_positive": int((r2[i] <= 0).sum()), "sequences": int(i.sum())}
    s["factor"] = factor
    s["fall"] = 100.0 * (rho <= 0.92 * factor)
    s["rise"] = 100.0 * (rho >= 1.08 * factor)
    s["fall_abs"] = 100.0 * (rho <= 0.92)
    s["rise_abs"] = 100.0 * (rho >= 1.08)
    s["between"] = s["fall"] - s["fall_abs"]
    s["between_rise"] = s["rise"] - s["rise_abs"]
    s["mean"] = log_change
    jobs = (s["s1"] == 1) & s["m1"].between(1, 12) & s["m2"].between(1, 12) & s["dist12"].between(10, 14) & s["s2_known"]
    s["jobloss"] = np.where(jobs, 100.0 * (s["s2"] == 2), np.nan)
    return bounds


def share(e, w, cl):
    codes = pd.factorize(cl)[0]
    G = codes.max() + 1
    a = np.bincount(codes, weights=w * e, minlength=G)
    b = np.bincount(codes, weights=w, minlength=G)
    p = a.sum() / b.sum()
    return float(p), float(np.sqrt(G / (G - 1.0) * np.sum(((a - p * b) / b.sum()) ** 2)))


def part_l(s):
    w, cl = s["w"].to_numpy(), s["t"].to_numpy()
    rows = []
    for c in CELLS + ["all"]:
        m = np.ones(len(s), dtype=bool) if c == "all" else (s["cell"] == c).to_numpy()
        row = {"cell": c, "sequences": int(m.sum())}
        for k in ("fall", "rise", "fall_abs", "rise_abs", "mean"):
            row[k], row["se_" + k] = share(s[k].to_numpy()[m], w[m], cl[m])
        jobs = m & s["jobloss"].notna().to_numpy()
        row["jobloss"], row["se_jobloss"] = share(s["jobloss"].to_numpy()[jobs], w[jobs], cl[jobs])
        row["sequences_jobs"] = int(jobs.sum())
        rows.append(row)
    by_cell = pd.DataFrame(rows).set_index("cell")
    pieces = {"sequences": s.groupby(["t", "cell"]).size().unstack("cell").reindex(columns=CELLS)}
    sw = s.groupby(["t", "cell"])["w"].sum().unstack("cell").reindex(columns=CELLS)
    for k in ("fall", "rise", "fall_abs", "rise_abs", "mean"):
        pieces[k] = (s[k] * s["w"]).groupby([s["t"], s["cell"]]).sum().unstack("cell").reindex(columns=CELLS) / sw
    years = pd.concat({k: v for k, v in pieces.items()}, axis=1)
    years.columns = ["%s_%s" % c for c in years.columns]
    years.insert(0, "aggregate_factor", s.groupby("t")["factor"].first())
    years.insert(0, "aggregate_growth", s.groupby("t")["x"].first())
    return by_cell, years


def cell_equation(d, ycol, xcol="x", ccol="cell", weighted=True, lags=False, rng=None, B=999):
    d = d[d[ycol].notna() & d[xcol].notna() & d[ccol].isin(CELLS)]
    if lags:
        d = d[d[["lag1", "lag2", "lag3"]].notna().all(axis=1)]
    y, x, m0, cl, c = d[ycol].to_numpy().astype(float), d[xcol].to_numpy().astype(float), d["m0"].to_numpy(), d["t"].to_numpy(), d[ccol].to_numpy()
    w = d["w"].to_numpy() if weighted else np.ones(len(d))
    months = [m for m in np.unique(m0) if m != 5 and (m0 == m).sum() >= 200]
    if len(months) and np.isin(m0, months).all():
        months.remove(max(months, key=lambda m: int((m0 == m).sum())))
    ind = [c == k for k in CELLS]
    cols = ind + [m0 == m for m in months]
    if lags:
        cols += [d["lag%d" % j].to_numpy() for j in (1, 2, 3)]
    base = np.column_stack(cols).astype(float)
    X = np.column_stack([base] + [x * i for i in ind])
    b, V, A = wls(X, y, w, cl)
    K = X.shape[1]
    bb, VV = b[K - 4:], V[K - 4:, K - 4:]
    out = {"n": int(len(d)), "years": int(len(np.unique(cl))), "regressors": int(K), "months": [int(m) for m in months],
           "loadings": bb.tolist(), "se": np.sqrt(np.diag(VV)).tolist(), "cov": VV.tolist(), "contrasts": {}}
    for name, v in CONTRASTS.items():
        v = np.array(v)
        se = float(np.sqrt(v @ VV @ v))
        out["contrasts"][name] = {"estimate": float(v @ bb), "se": se, "t": float(v @ bb) / se}
    if rng is not None:
        cf = np.zeros(K)
        cf[K - 4], cf[K - 3] = 1.0, -1.0
        Xr = np.column_stack([base, x * (ind[0] | ind[1]), x * ind[2], x * ind[3]])
        out["p_wild"] = float(wild(X, Xr, y, w, cl, cf, A, rng, B))
    return out


def classes(P):
    G = logm(P).real
    unit = lambda i, j: np.eye(NZ)[i][:, None] * (np.eye(NZ)[j] - np.eye(NZ)[i])[None, :]
    free = np.array([unit(i, j).ravel() for i in range(NZ) for j in range(NZ) if j != i]).T
    bd = np.array([expm_frechet(G, unit(i, j), compute_expm=False).ravel() for i in range(NZ) for j in (i - 1, i + 1) if 0 <= j < NZ]).T
    up, dn = np.triu(P, 1), np.tril(P, -1)
    d1 = up + dn
    d1 = d1 - np.diag(d1.sum(1))
    d2 = up - dn
    d2 = d2 - np.diag(d2.sum(1))
    return (("birth-death", bd), ("free", free), ("README", np.stack([d1.ravel(), d2.ravel()], axis=1)))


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


def centred(gp, Mp, d, V, r, c, equalise):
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
        if not equalise:
            return Q @ (lam * a * hq)
        mu = (lam * np.sum(bq * a * hq) - d) / np.sum(bq * a * bq)
        return Q @ (a * (lam * hq - mu * bq))

    if equalise:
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


def load_model(path, lag):
    D = np.load(path)
    P = D["P"]
    mass, d, cm = D["mass_%d" % lag], float(D["d_ann_%d" % lag]), D["cellmass_%d" % lag]
    Pq = np.zeros((2, 4))
    Pq[0, :2] = cm[0] / cm[0].sum()
    Pq[1, 2:] = cm[1] / cm[1].sum()
    keys = ["fall8", "rise8", "mean"]
    C = np.concatenate([D["Gf_%d" % lag], D["g_ann_%d" % lag][None]] + [D["rows_%s_%d" % (k, lag)] for k in keys])
    T = D["Gf_%d" % lag].shape[0]
    out = {"d": d, "Pq": Pq, "xm": float(D["x_model"]), "xa": float(D["agg_cum"]), "classes": {},
           "levels": {k: D["lev_%s_%d" % (k, lag)].ravel().tolist() for k in keys}}
    for name, Z in classes(P):
        Wm = whiten(C, Z, mass, P, T)
        Aw, gw = Wm[:T], Wm[T]
        _, sv, Vt = np.linalg.svd(Aw, full_matrices=False)
        keep = Vt[sv > sv[0] * 1e-11]
        proj = lambda R: R - (R @ keep.T) @ keep
        gp = proj(gw[None])[0]
        obs = [proj(Wm[T + 1 + 4 * i:T + 5 + 4 * i]) for i in range(3)]
        out["classes"][name] = {"gp": gp, "fall": obs[0], "rise": obs[1], "mean": obs[2], "aggregates_only": .5 * d * d / float(gp @ gp)}
    out["K0"] = out["classes"]["free"]["aggregates_only"]
    return out


def exercise_c(mod, b, V, b12, v12, Pq_survey, labels):
    rows = []
    d, K0 = mod["d"], mod["K0"]
    for conv, f in (("income", mod["xm"]), ("output", mod["xa"])):
        for shares, Pq in (("model", mod["Pq"]), ("survey", Pq_survey)):
            Pq3 = np.kron(np.eye(3), Pq)
            sets = (("main", ("fall",), b * f, V * f * f, Pq), ("extension", ("fall", "rise", "mean"), b12 * f, np.diag(v12) * f * f, Pq3))
            for ins, keys, c4, V4, Pm in sets:
                c2, V2 = Pm @ c4, Pm @ V4 @ Pm.T
                dist4 = float(np.sqrt(c4 @ np.linalg.solve(V4, c4)))
                dist2 = float(np.sqrt(c2 @ np.linalg.solve(V2, c2)))
                for name, cl in mod["classes"].items():
                    M4 = np.vstack([cl[k] for k in keys])
                    M2 = Pm @ M4
                    for r in RADII:
                        k4, k2 = solve(cl["gp"], M4, d, V4, r)[0], solve(cl["gp"], M2, d, V2, r)[0]
                        e4, m4 = centred(cl["gp"], M4, d, V4, r, c4, False)
                        e2, m2 = centred(cl["gp"], M2, d, V2, r, c2, False)
                        p4, n4 = centred(cl["gp"], M4, d, V4, r, c4, True)
                        p2, n2 = centred(cl["gp"], M2, d, V2, r, c2, True)
                        rows.append({**labels, "conversion": conv, "shares": shares, "set": ins, "class": name, "radius": r,
                                     "K0": K0, "aggregates_only": cl["aggregates_only"], "distance_reference_4": dist4, "distance_reference_2": dist2,
                                     "K2": k2, "K4": k4, "G": k4 / k2,
                                     "entry_2": e2, "entry_4": e4, "equalise_2": p2, "equalise_4": p4,
                                     "additional_2": p2 - e2, "additional_4": p4 - e4, "min_radius_equalise_2": n2, "min_radius_equalise_4": n4})
    return rows


def loading_row(estimate, outcome, r):
    out = {"estimate": estimate, "outcome": outcome, "n": r["n"], "years": r["years"]}
    for i, c in enumerate(CELLS):
        out["loading_" + c], out["se_" + c] = r["loadings"][i], r["se"][i]
    for name, v in r["contrasts"].items():
        out[name], out["se_" + name], out["t_" + name] = v["estimate"], v["se"], v["t"]
    out["p_wild"] = r.get("p_wild", np.nan)
    return out


def show(name, r):
    k = r["contrasts"]["bands_without"]
    print("%-40s n %7d years %2d | loadings %s | primary contrast %8.4f (%.4f) t %6.2f%s" % (
        name, r["n"], r["years"], " ".join("%8.4f (%.4f)" % (b, e) for b, e in zip(r["loadings"], r["se"])), k["estimate"], k["se"], k["t"],
        " | wild p %.3f" % r["p_wild"] if "p_wild" in r else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", required=True)
    ap.add_argument("--aggregates", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--B", type=int, default=999)
    ap.add_argument("--simulated", type=int, default=None)
    args = ap.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    np.set_printoptions(linewidth=220, precision=4, suppress=True)
    x = p3.growth(args.aggregates)
    du = unemployment(args.aggregates)
    core = p3.load_core(args.core, outcomes=args.simulated is None)
    _, s, _ = p3.prepare(core, x)
    tally = {"sequences": int(len(s)), **{k: int(v) for k, v in s.groupby("cell").size().items()}}
    if tally != EXPECTED:
        raise SystemExit("The sample does not match step 2: %s" % tally)
    s = add_variables(core, s)
    if args.simulated is not None:
        if not (s["income2"].isna().all() and s["s2"].isna().all()):
            raise SystemExit("True outcomes in memory during a run on simulated outcomes")
        simulate(s, args.simulated)
        print("RUN ON SIMULATED OUTCOMES, seed %d: no true outcome enters the calculations" % args.simulated)
    else:
        print("SINGLE OPENING OF SPECIFICATION 3: true outcomes")
    print("Bootstrap seed %d, draws %d" % (args.seed, args.B))
    print("Sample: %d sequences, years t %d-%d; cells %s" % (len(s), s["t"].min(), s["t"].max(), {k: tally[k] for k in CELLS}))
    bounds = outcomes(s)
    s["du"] = s["t"].map(du)
    for j in (1, 2, 3):
        s["lag%d" % j] = (s["t"] - j).map(x)
    R = {"seed": args.seed, "draws": args.B, "simulated": args.simulated, "sample": tally, "years": bounds}
    print("\n=== AGGREGATE FACTOR AND BOUNDS OF THE MEAN, BY YEAR t ===")
    print(pd.DataFrame(bounds).T.round(4).to_string())

    print("\n=== PART L: LEVELS BY CELL (weighted shares in per cent; standard errors clustered by year) ===")
    by_cell, years = part_l(s)
    print(by_cell.round(3).to_string())
    R["part_l"] = by_cell.reset_index().to_dict("records")
    q = s.groupby("cell")["w"].sum().reindex(CELLS).to_numpy()
    Pq_survey = np.zeros((2, 4))
    Pq_survey[0, :2] = q[:2] / q[:2].sum()
    Pq_survey[1, 2:] = q[2:] / q[2:].sum()
    R["survey_shares"] = Pq_survey.tolist()

    print("\n=== PART V: CYCLICAL LOADINGS BY CELL (points per 1%% of real aggregate labour income; cells: %s) ===" % ", ".join(CELLS))
    rng = np.random.default_rng(args.seed)
    V_ = {"fall": cell_equation(s, "fall", rng=rng, B=args.B)}
    for k in OUTCOMES[1:]:
        V_[k] = cell_equation(s, k)
    for k in OUTCOMES:
        show(k, V_[k])
    R["part_v"] = V_
    pr = V_["fall"]
    b, Vb = np.array(pr["loadings"]), np.array(pr["cov"])
    print("Covariance matrix of the four loadings of relative falls:")
    print(Vb)
    print("Correlations:")
    print(Vb / np.sqrt(np.outer(np.diag(Vb), np.diag(Vb))))
    for k in ("fall", "rise"):
        absolute, between = ("fall_abs", "between") if k == "fall" else ("rise_abs", "between_rise")
        discrepancy = np.max(np.abs(np.array(V_[k]["loadings"]) - np.array(V_[absolute]["loadings"]) - np.array(V_[between]["loadings"])))
        print("Decomposition, %s: relative = absolute + between cut-offs, largest discrepancy %.2e" % (k, discrepancy))
        for i, c in enumerate(CELLS):
            print("   %-12s relative %8.4f (%.4f) = absolute %8.4f (%.4f) + between cut-offs %8.4f (%.4f)" % (
                c, V_[k]["loadings"][i], V_[k]["se"][i], V_[absolute]["loadings"][i], V_[absolute]["se"][i], V_[between]["loadings"][i], V_[between]["se"][i]))
        z = [V_[e]["contrasts"]["bands_without"] for e in (k, absolute, between)]
        print("   primary contrast: relative %8.4f (%.4f) = absolute %8.4f (%.4f) + between cut-offs %8.4f (%.4f)" % (
            z[0]["estimate"], z[0]["se"], z[1]["estimate"], z[1]["se"], z[2]["estimate"], z[2]["se"]))
    print("Other contrasts on relative falls: %s" % {k: "%.4f (%.4f) t %.2f" % (v["estimate"], v["se"], v["t"]) for k, v in pr["contrasts"].items()})

    checks = {
        "three lags": cell_equation(s, "fall", lags=True),
        "unemployment": cell_equation(s, "fall", xcol="du"),
        "without t=2019 and t=2020": cell_equation(s[~s["t"].isin([2019, 2020])], "fall"),
        "2004-2013": cell_equation(s[s["t"] <= 2013], "fall"),
        "2014-2023": cell_equation(s[s["t"] >= 2014], "fall"),
        "unweighted": cell_equation(s, "fall", weighted=False),
    }
    d = s[s["g1"] >= 0].copy()
    d["cell_g1"] = cell_names(d["g1"].to_numpy(), d["low"].to_numpy())
    checks["liquidity at interview t+1"] = cell_equation(d, "fall", ccol="cell_g1")
    d = s[s["income0"].notna()].copy()
    d["cell_r0"] = cell_names(d["g"].to_numpy(), band(d, "income0", 1.0 / 3.0))
    checks["band from income of year t-1"] = cell_equation(d, "fall", ccol="cell_r0")
    d = s.copy()
    d["cell_med"] = cell_names(d["g"].to_numpy(), band(d, "income1", 0.5))
    checks["cut-off at the median"] = cell_equation(d, "fall", ccol="cell_med")
    checks["absolute direction"] = V_["fall_abs"]
    print("Checks on relative falls")
    for k, v in checks.items():
        show(k, v)
    R["checks"] = checks

    print("\n=== EXERCISE C ===")
    b12 = np.concatenate([V_[k]["loadings"] for k in ("fall", "rise", "mean")])
    v12 = np.concatenate([np.array(V_[k]["se"]) ** 2 for k in ("fall", "rise", "mean")])
    rows_c, group_table = [], {}
    for cal, na, T in CONFIG:
        ref = json.load(open(os.path.join(args.models, "exercises_%s_%d_%d.json" % (cal, na, T))))
        for lag in (2, 0):
            mod = load_model(os.path.join(args.models, "model_%s_%d_%d.npz" % (cal, na, T)), lag)
            for name, cl in mod["classes"].items():
                a = ref["definitions"][str(lag)]["classes"][name]["cutoffs"]["8"]["main"]["A"]
                k4, k2 = solve(cl["gp"], cl["fall"], mod["d"])[0], solve(cl["gp"], mod["Pq"] @ cl["fall"], mod["d"])[0]
                if abs(k4 / a["K4"] - 1) > 1e-8 or abs(k2 / a["K2"] - 1) > 1e-8:
                    raise SystemExit("Step 3 is not recovered: %s %d %d %s" % (cal, na, lag, name))
            tags = {"calibration": cal, "grid": na, "group_at": "end second quarter" if lag == 2 else "end fourth quarter"}
            rows_c += exercise_c(mod, b, Vb, b12, v12, Pq_survey, tags)
            if lag == 2:
                Pq = mod["Pq"]
                group_table["%s_%d" % (cal, na)] = {"shares": Pq.tolist(), "loadings": (Pq @ b).tolist(), "se": np.sqrt(np.diag(Pq @ Vb @ Pq.T)).tolist(),
                                              "model_levels": mod["levels"], "income_growth": mod["xm"], "output_growth": mod["xa"]}
    print("Step 3 is recovered in all configurations (costs with exact moments, relative discrepancy below 1e-8)")
    group_table["survey"] = {"shares": Pq_survey.tolist(), "loadings": (Pq_survey @ b).tolist(), "se": np.sqrt(np.diag(Pq_survey @ Vb @ Pq_survey.T)).tolist()}
    R["group_loadings"] = group_table
    print("Loadings of the two liquidity groups (without, with), aggregated with the matrix of shares:")
    for k, v in group_table.items():
        print("   shares %-10s %s | loadings %8.4f (%.4f) %8.4f (%.4f)" % (k, np.round(np.array(v["shares"])[[0, 0, 1, 1], [0, 1, 2, 3]], 4).tolist(), v["loadings"][0], v["se"][0], v["loadings"][1], v["se"][1]))
    for k in ("liquid_480", "total_480"):
        lm = group_table[k]["model_levels"]
        print("   levels in the reference model, %s: falls %s | rises %s | means %s" % (k, np.round(lm["fall8"], 2).tolist(), np.round(lm["rise8"], 2).tolist(), np.round(lm["mean"], 2).tolist()))
    C = pd.DataFrame(rows_c)
    for k in ("aggregates_only", "K2", "K4", "entry_2", "entry_4", "equalise_2", "equalise_4", "additional_2", "additional_4"):
        C[k + "/K0"] = C[k] / C["K0"]
    C["N_K2"], C["N_K4"] = 5.411 / C["K2"], 5.411 / C["K4"]
    m = (C["group_at"] == "end second quarter") & (C["conversion"] == "income") & (C["shares"] == "model")
    cols = ["calibration", "grid", "class", "radius", "distance_reference_2", "distance_reference_4", "aggregates_only/K0", "K2/K0", "K4/K0", "G", "N_K2", "N_K4"]
    print("Main C: centred on the reference, estimated covariance; relative falls; conversion by income; model shares; group at the end of the second quarter")
    print(C[m & (C["set"] == "main")][cols].round(4).to_string(index=False))
    cols2 = ["calibration", "grid", "class", "radius", "entry_2/K0", "entry_4/K0", "equalise_2/K0", "equalise_4/K0", "additional_2/K0", "additional_4/K0", "min_radius_equalise_2", "min_radius_equalise_4"]
    print("Secondary C: centred on the estimated loadings")
    print(C[m & (C["set"] == "main")][cols2].round(4).to_string(index=False))
    print("Extension (falls, rises and means, variances only), birth-death class")
    print(C[m & (C["set"] == "extension") & (C["class"] == "birth-death")][cols + cols2[4:]].round(4).to_string(index=False))
    print("Checks, birth-death class, relative falls, radius 2: conversion, shares and definition of the group")
    n = (C["set"] == "main") & (C["class"] == "birth-death") & (C["radius"] == 2.0)
    print(C[n][["calibration", "grid", "group_at", "conversion", "shares", "distance_reference_2", "distance_reference_4", "K2/K0", "K4/K0", "G", "entry_2/K0", "entry_4/K0", "additional_2/K0", "additional_4/K0"]].round(4).to_string(index=False))
    R["exercise_c"] = C.to_dict("records")

    print("\n=== READING FIXED BEFORE THE OPENING ===")
    k = pr["contrasts"]["bands_without"]
    verdict = "clear" if abs(k["t"]) > 4 else "indicative" if abs(k["t"]) >= 2 else "the two bands are not distinguished at this precision"
    print("Primary contrast (without liquidity: lower band minus upper band, relative falls): %.4f, standard error %.4f, ratio %.2f, wild bootstrap p-value %.3f -> %s" % (k["estimate"], k["se"], k["t"], pr["p_wild"], verdict))
    for e in ("fall_abs", "mean"):
        z = V_[e]["contrasts"]["bands_without"]
        print("   same contrast, %s: %.4f (%.4f), ratio %.2f" % (e, z["estimate"], z["se"], z["t"]))
    g = C[m & (C["set"] == "main") & (C["class"] == "birth-death") & (C["radius"] == 2.0) & (C["calibration"] == "liquid") & (C["grid"] == 480)].iloc[0]
    verdict = "the distinction by income adds information at the precision of the ECV" if g["G"] >= 1.25 else "modest gain" if g["G"] >= 1.05 else "no appreciable gain at this precision"
    print("G of the main exercise C (liquid, birth-death, radius 2): %.4f, with K for two groups %.4f and K for four cells %.4f in multiples of K0 (aggregates only %.4f) -> %s" % (
        g["G"], g["K2/K0"], g["K4/K0"], g["aggregates_only/K0"], verdict))
    position = lambda v: "outside" if v > 2 else "inside"
    print("Distance of the reference from the estimated loadings: %.3f with four cells (%s the ellipsoid of radius 2), %.3f with two groups (%s)" % (
        g["distance_reference_4"], position(g["distance_reference_4"]), g["distance_reference_2"], position(g["distance_reference_2"])))
    print("Secondary C in the same configuration, in multiples of K0: entry %.4f and %.4f, equalisation %.4f and %.4f, additional cost of equalisation %.4f and %.4f (two groups, four cells)" % (
        g["entry_2/K0"], g["entry_4/K0"], g["equalise_2/K0"], g["equalise_4/K0"], g["additional_2/K0"], g["additional_4/K0"]))
    R["reading"] = {"contrast": k, "p_wild": pr["p_wild"], "G": float(g["G"]), "K2/K0": float(g["K2/K0"]), "K4/K0": float(g["K4/K0"]),
                    "distance_4": float(g["distance_reference_4"]), "distance_2": float(g["distance_reference_2"])}

    tag = "simulated" if args.simulated is not None else "opening"
    os.makedirs(args.out, exist_ok=True)
    json.dump(R, open(os.path.join(args.out, "%s_results.json" % tag), "w"), indent=1, default=float)
    by_cell.to_csv(os.path.join(args.out, "%s_levels.csv" % tag))
    years.to_csv(os.path.join(args.out, "%s_levels_by_year.csv" % tag))
    rows = [loading_row("main", e, V_[e]) for e in OUTCOMES] + [loading_row(n_, "fall", v) for n_, v in checks.items() if n_ != "absolute direction"]
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "%s_loadings.csv" % tag), index=False)
    C.to_csv(os.path.join(args.out, "%s_exercise_c.csv" % tag), index=False)


if __name__ == "__main__":
    main()
