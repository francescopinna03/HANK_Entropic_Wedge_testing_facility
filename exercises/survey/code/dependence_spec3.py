import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import opening_spec3 as op
import panel_spec3 as p3
from panel_spec2 import csum, wild

CELLS = p3.CELLS
DIGEST = "71849b34f459f96d5f7a97a9fe067b81040ad945ad6664b9c1773011ae119e71"
LAGS = (1, 2)
RADII = (2.0, 3.0)
CALIBRATIONS = (("liquid", 480, 64), ("total", 480, 64))
THRESHOLDS = (4.0, 2.0)
CRITICAL_VALUES = ((0.0, 2.15), (0.3, 2.56), (0.5, 2.84), (0.8, 3.08))


def design(d):
    d = d[d["fall"].notna() & d["x"].notna() & d["cell"].isin(CELLS)]
    y, x, m0, cl, c = d["fall"].to_numpy().astype(float), d["x"].to_numpy().astype(float), d["m0"].to_numpy(), d["t"].to_numpy(), d["cell"].to_numpy()
    w = d["w"].to_numpy()
    months = [m for m in np.unique(m0) if m != 5 and (m0 == m).sum() >= 200]
    if len(months) and np.isin(m0, months).all():
        months.remove(max(months, key=lambda m: int((m0 == m).sum())))
    ind = [c == k for k in CELLS]
    base = np.column_stack(ind + [m0 == m for m in months]).astype(float)
    return base, np.column_stack([x * i for i in ind]), y, w, cl, c


def scores(X, y, w, cl):
    XtW = X.T * w
    A = np.linalg.inv(XtW @ X)
    b = A @ (XtW @ y)
    years, codes = np.unique(cl, return_inverse=True)
    S = csum(X * (w * (y - X @ b))[:, None], codes, len(years))
    N, K = X.shape
    G = len(years)
    return b, A, S, years, (G / (G - 1.0)) * ((N - 1.0) / (N - K))


def variance(A, S, years, L, fac):
    O = S.T @ S
    for l in range(1, L + 1):
        i = np.where(years[l:] - years[:-l] == l)[0]
        Gm = S[i + l].T @ S[i]
        O = O + (1.0 - l / (L + 1.0)) * (Gm + Gm.T)
    return A @ O @ A * fac


def autocorrelations(psi, years):
    out = []
    for l in LAGS:
        i = np.where(years[l:] - years[:-l] == l)[0]
        out.append(float(np.sum(psi[i + l] * psi[i]) / np.sum(psi * psi)))
    return out


def disturbances(res, w, cl, c, years):
    out = np.zeros((len(years), 4))
    for j, k in enumerate(CELLS):
        m = c == k
        codes = np.searchsorted(years, cl[m])
        out[:, j] = np.bincount(codes, weights=w[m] * res[m], minlength=len(years)) / np.bincount(codes, weights=w[m], minlength=len(years))
    return out


def centred_autocorrelations(u, years):
    u = u - u.mean()
    out = []
    for l in LAGS:
        i = np.where(years[l:] - years[:-l] == l)[0]
        out.append(float(np.sum(u[i + l] * u[i]) / np.sum(u * u)))
    return out


def holds(t):
    passed = [rho for rho, critical_value in CRITICAL_VALUES if abs(t) > critical_value]
    return "never" if not passed else "up to %.1f" % max(passed)


def null_space(v):
    return np.linalg.svd(np.asarray(v, dtype=float)[None])[2][1:].T


def leave_one_out(s, stat):
    rows, loadings = [], []
    for a in sorted(s["t"].unique()):
        r = op.cell_equation(s[s["t"] != a], "fall")
        bb, VV = np.array(r["loadings"]), np.array(r["cov"])
        row = {"year_left_out": int(a), "sequences": r["n"], "regressors": r["regressors"]}
        for i, c in enumerate(CELLS):
            row["loading_" + c] = float(bb[i])
        for name, v in stat.items():
            row[name], row["se_" + name] = float(v @ bb), float(np.sqrt(v @ VV @ v))
        rows.append(row)
        loadings.append(bb)
    return pd.DataFrame(rows), np.array(loadings)


def reduced(gp, M):
    B = np.vstack([gp[None], M])
    U, sv, _ = np.linalg.svd(B, full_matrices=False)
    k = int((sv > sv[0] * 1e-12).sum())
    US = (U * sv)[:, :k]
    return US[0], US[1:]


def entry(b0, B1, W, c, r):
    if c @ W @ c <= r * r:
        return np.zeros(len(b0))
    N, h = B1.T @ W @ B1, B1.T @ W @ c
    y = lambda lam: np.linalg.solve(np.eye(len(b0)) + lam * N, lam * h)
    q = lambda lam: (B1 @ y(lam) - c) @ W @ (B1 @ y(lam) - c) - r * r
    hi = 1.0 / np.trace(N)
    while q(hi) > 0:
        hi *= 10
    return y(brentq(q, 0.0, hi, xtol=1e-300, rtol=1e-14))


def closure(gp, M, d, V, r, c, A, phiE):
    cost = lambda phi: op.centred(gp, M, phi * d, V, r, c, True)[0]
    if cost(phiE) > A * (1 + 1e-12):
        return np.nan
    step, lo, hi = 0.25, phiE, phiE + 0.25
    while cost(hi) <= A:
        step *= 2
        lo, hi = hi, hi + step
    for _ in range(60):
        mid = .5 * (lo + hi)
        if cost(mid) <= A:
            lo = mid
        else:
            hi = mid
    return lo


def gap(mod, b, V, labels):
    rows = []
    d, K0, f, Pq = mod["d"], mod["K0"], mod["xm"], mod["Pq"]
    cl = mod["classes"]["birth-death"]
    A, gp = cl["aggregates_only"], cl["gp"]
    yA = gp * (d / float(gp @ gp))
    for set_name, M, V_, c in (("two groups", Pq @ cl["fall"], Pq @ V @ Pq.T * f * f, Pq @ b * f), ("four cells", cl["fall"], V * f * f, b * f)):
        b0, B1 = reduced(gp, M)
        W = np.linalg.inv(V_)
        for r in RADII:
            yE = entry(b0, B1, W, c, r)
            phiE = float(b0 @ yE) / d
            T = op.centred(gp, M, d, V_, r, c, True)[0]
            rows.append({**labels, "set": set_name, "radius": r, "distance_reference": float(np.sqrt(c @ W @ c)),
                         "radius_free_equalise": float(np.sqrt((M @ yA - c) @ W @ (M @ yA - c))),
                         "aggregates_only": A / K0, "entry": .5 * float(yE @ yE) / K0, "equalise": T / K0, "equalise_extra": T / A - 1.0,
                         "closure_at_entry": phiE, "smallest_remaining_gap": 1.0 - closure(gp, M, d, V_, r, c, A, phiE)})
    return rows


def verdict(t):
    return "clear" if abs(t) > THRESHOLDS[0] else "indicative" if abs(t) >= THRESHOLDS[1] else "not distinguishable"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--core", required=True)
    parser.add_argument("--aggregates", required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("--record", required=True)
    parser.add_argument("--gap", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--B", type=int, default=999)
    parser.add_argument("--simulated", type=int, default=None)
    args = parser.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    np.set_printoptions(linewidth=220, precision=5, suppress=True)
    if hashlib.sha256(open(op.__file__, "rb").read()).hexdigest() != DIGEST:
        raise SystemExit("The script of the opening is not the recorded one")
    record_opening = json.load(open(args.record))
    if record_opening["simulated"] != args.simulated or record_opening["seed"] != args.seed or record_opening["draws"] != args.B:
        raise SystemExit("The record does not correspond to this run")
    x = p3.growth(args.aggregates)
    core = p3.load_core(args.core, outcomes=args.simulated is None)
    _, s, _ = p3.prepare(core, x)
    tally = {"sequences": int(len(s)), **{k: int(v) for k, v in s.groupby("cell").size().items()}}
    if tally != op.EXPECTED:
        raise SystemExit("The sample does not match that of the opening: %s" % tally)
    if args.simulated is not None:
        if not (s["income2"].isna().all() and s["s2"].isna().all()):
            raise SystemExit("True outcomes in memory during a run on simulated outcomes")
        op.simulate(s, args.simulated)
        print("RUN ON SIMULATED OUTCOMES, seed %d: no true outcome enters the calculations" % args.simulated)
    else:
        print("EXPLORATORY CHECK ON DEPENDENCE ACROSS YEARS: true outcomes, after the opening")
    print("Bootstrap seed %d, draws %d" % (args.seed, args.B))
    print("Sample: %d sequences, years t %d-%d; cells %s" % (len(s), s["t"].min(), s["t"].max(), {k: tally[k] for k in CELLS}))
    op.outcomes(s)

    print("\n=== THE REGRESSION OF THE OPENING IS RECOVERED ===")
    r0 = op.cell_equation(s, "fall", rng=np.random.default_rng(args.seed), B=args.B)
    rr = record_opening["part_v"]["fall"]
    discrepancies = {"loadings": float(np.max(np.abs(np.array(r0["loadings"]) - np.array(rr["loadings"])))),
                     "covariance": float(np.max(np.abs(np.array(r0["cov"]) - np.array(rr["cov"])))),
                     "p_wild": abs(r0["p_wild"] - rr["p_wild"])}
    print("Discrepancies from the record: loadings %.2e, covariance %.2e, bootstrap p-value %.2e" % (discrepancies["loadings"], discrepancies["covariance"], discrepancies["p_wild"]))
    if max(discrepancies.values()) > 1e-9:
        raise SystemExit("The regression of the opening is not recovered")
    base, Z, y, w, cl, cell = design(s)
    X = np.column_stack([base, Z])
    K = X.shape[1]
    b, A, S, years, fac = scores(X, y, w, cl)
    E = disturbances(y - X @ b, w, cl, cell, years)
    V = {L: variance(A, S, years, L, fac)[K - 4:, K - 4:] for L in (0,) + LAGS}
    bb = b[K - 4:]
    discrepancies["design_loadings"] = float(np.max(np.abs(bb - np.array(r0["loadings"]))))
    discrepancies["design_covariance"] = float(np.max(np.abs(V[0] - np.array(r0["cov"]))))
    print("Design rebuilt: regressors %d, years %d, consecutive %s; discrepancies from that regression: loadings %.2e, covariance with lag 0 %.2e" % (
        K, len(years), bool(np.all(np.diff(years) == 1)), discrepancies["design_loadings"], discrepancies["design_covariance"]))
    if K != r0["regressors"] or max(discrepancies["design_loadings"], discrepancies["design_covariance"]) > 1e-9:
        raise SystemExit("The rebuilt design does not match that of the opening")
    eigenvalues = {L: float(np.linalg.eigvalsh(V[L]).min()) for L in V}
    if min(eigenvalues.values()) <= 0:
        raise SystemExit("A covariance matrix is not positive definite: %s" % eigenvalues)

    mod = {cal: op.load_model(os.path.join(args.models, "model_%s_%d_%d.npz" % (cal, na, T)), 2) for cal, na, T in CALIBRATIONS}
    Pq = mod["liquid"]["Pq"]
    if np.max(np.abs(Pq - np.array(record_opening["group_loadings"]["liquid_480"]["shares"]))) > 1e-12:
        raise SystemExit("The model shares are not those of the record")
    stat = {"primary": np.array([1.0, -1.0, 0.0, 0.0]), "standardised": np.array([1.0, 2.0, -1.0, -2.0]) / 3.0, "model_shares": Pq[0] - Pq[1]}
    print("Weights of the three statistics on the cells %s:" % ", ".join(CELLS))
    for name, v in stat.items():
        print("   %-15s %s" % (name, np.round(v, 6).tolist()))

    print("\n=== ESTIMATES LEAVING OUT ONE YEAR AT A TIME ===")
    T1, loadings1 = leave_one_out(s, stat)
    print(T1.round(4).to_string(index=False))
    G = len(T1)
    Vj = (G - 1.0) / G * (loadings1 - bb).T @ (loadings1 - bb)
    print("Regressors in the %d estimates: %s" % (G, sorted(T1["regressors"].unique().tolist())))

    print("\n=== VARIANCES WITH CORRELATION BETWEEN NEARBY YEARS (Bartlett kernel on the scores by year) ===")
    for L in V:
        print("Maximum lag %d: standard errors of the four loadings %s | smallest eigenvalue %.3e" % (L, np.round(np.sqrt(np.diag(V[L])), 4).tolist(), eigenvalues[L]))
    print("Jackknife by year: standard errors of the four loadings %s" % np.round(np.sqrt(np.diag(Vj)), 4).tolist())

    rows = []
    for name, v in stat.items():
        cf = np.zeros(K)
        cf[K - 4:] = v
        p = float(wild(X, np.column_stack([base, Z @ null_space(v)]), y, w, cl, cf, A, np.random.default_rng(args.seed), args.B))
        estimate = float(v @ bb)
        se = {"year": float(np.sqrt(v @ V[0] @ v)), "lag_1": float(np.sqrt(v @ V[1] @ v)), "lag_2": float(np.sqrt(v @ V[2] @ v)), "jackknife": float(np.sqrt(v @ Vj @ v))}
        rho = autocorrelations(S @ (A @ cf), years)
        rho_s = centred_autocorrelations(E @ v, years)
        t1 = T1[name].to_numpy()
        j = int(np.argmax(np.abs(t1 - estimate)))
        row = {"statistic": name, "estimate": estimate}
        for k, e in se.items():
            row["se_" + k], row["ratio_" + k] = e, estimate / e
        row.update({"p_wild": p, "autocorrelation_scores_1": rho[0], "autocorrelation_scores_2": rho[1],
                    "autocorrelation_disturbances_1": rho_s[0], "autocorrelation_disturbances_2": rho_s[1],
                    "smallest_without_one_year": float(t1.min()), "largest_without_one_year": float(t1.max()),
                    "most_influential_year": int(T1["year_left_out"].iloc[j]), "estimate_without_that_year": float(t1[j]),
                    "stable_sign": bool(np.all(np.sign(t1) == np.sign(estimate))),
                    "smallest_ratio_without_one_year": float(np.min(np.abs(t1 / T1["se_" + name].to_numpy()))),
                    "largest_se": max(se.values()), "prudent_ratio": estimate / max(se.values()), "reading": verdict(estimate / max(se.values())),
                    "holds_at_5_per_cent": holds(estimate / se["jackknife"])})
        rows.append(row)
    T2 = pd.DataFrame(rows)
    print("\n=== THE THREE STATISTICS ===")
    print(T2.set_index("statistic").T.to_string())
    print("Disturbances by year and cell (weighted means of the residuals, percentage points): standard deviation by cell %s" % np.round(E.std(axis=0, ddof=1), 3).tolist())
    print("Simulated 5%% critical values for the ratio with the jackknife standard error, by autocorrelation of the disturbances across years: %s" % ", ".join("%.1f: %.2f" % c for c in CRITICAL_VALUES))
    discrepancies["p_primary"] = abs(float(T2.loc[T2["statistic"] == "primary", "p_wild"].iloc[0]) - rr["p_wild"])
    print("The p-value of the primary contrast with the general constraint differs from that of the record by %.2e" % discrepancies["p_primary"])

    print("\n=== SMALLEST REMAINING GAP WITH THE ALTERNATIVE COVARIANCES (birth-death class, grid 480, conversion by income, model shares; costs in multiples of K0) ===")
    if np.linalg.eigvalsh(Vj).min() <= 0:
        raise SystemExit("The jackknife covariance is not positive definite")
    rows = []
    for cal, na, _ in CALIBRATIONS:
        for name, Vc in (("by year", V[0]), ("lag 1", V[1]), ("lag 2", V[2]), ("jackknife", Vj)):
            rows += gap(mod[cal], bb, Vc, {"calibration": cal, "grid": na, "covariance": name})
    T3 = pd.DataFrame(rows)
    print(T3.round(4).to_string(index=False))
    if args.gap is not None:
        D = pd.read_csv(args.gap)
        D = D[(D["grid"] == 480) & (D["conversion"] == "income") & (D["shares"] == "model") & (D["class"] == "birth-death")]
        z = T3[T3["covariance"] == "by year"].merge(D, on=["calibration", "set", "radius"], suffixes=("", "_record"))
        discrepancies["gap"] = float(np.max(np.abs(z["smallest_remaining_gap"] - z["smallest_remaining_gap_record"])))
        discrepancies["equalise"] = float(np.max(np.abs(z["equalise"] - z["equalise_record"])))
        print("With the covariance by year the calculation of 21 December is recovered in %d rows: discrepancy on the gap %.2e, on the equalisation %.2e" % (len(z), discrepancies["gap"], discrepancies["equalise"]))
        if len(z) != 8 or max(discrepancies["gap"], discrepancies["equalise"]) > 1e-6:
            raise SystemExit("The calculation of the gap of 21 December is not recovered")

    tag = "simulated_dependence" if args.simulated is not None else "dependence"
    os.makedirs(args.out, exist_ok=True)
    R = {"seed": args.seed, "draws": args.B, "simulated": args.simulated, "sample": tally, "years": years.tolist(), "regressors": int(K), "factor": fac,
         "weights": {k: v.tolist() for k, v in stat.items()}, "loadings": bb.tolist(), "covariances": {str(L): V[L].tolist() for L in V}, "jackknife_covariance": Vj.tolist(),
         "disturbances": E.tolist(), "critical_values": [list(c) for c in CRITICAL_VALUES],
         "discrepancies": discrepancies, "statistics": T2.to_dict("records"), "leave_one_out": T1.to_dict("records"), "gap": T3.to_dict("records")}
    json.dump(R, open(os.path.join(args.out, "%s_results.json" % tag), "w"), indent=1, default=float)
    T1.to_csv(os.path.join(args.out, "%s_years.csv" % tag), index=False)
    T2.to_csv(os.path.join(args.out, "%s_statistics.csv" % tag), index=False)
    T3.to_csv(os.path.join(args.out, "%s_gap.csv" % tag), index=False)


if __name__ == "__main__":
    main()
