import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd

import opening_spec3 as op
import dependence_spec3 as dep
import panel_spec3 as p3
from panel_spec2 import wild

CELLS = p3.CELLS
DIGESTS = ((op, "71849b34f459f96d5f7a97a9fe067b81040ad945ad6664b9c1773011ae119e71"), (dep, "91d6b607cd1cf68cbcdc5a9596c238428df929000dd4846c49f5b2c1f350006f"))
LAST_YEAR_BASE_2004 = 2008
LAST_RELEASE_BASE_2004 = 2010
OUTCOMES = ("fall", "rise", "mean", "fall_abs")
VARIANTS = ("opening", "level_shift", "base_2013")
CRITICAL_VALUES = {"level_shift": ((0.0, 2.22), (0.3, 2.58), (0.5, 2.91), (0.8, 3.35)), "base_2013": ((0.0, 2.27), (0.3, 2.69), (0.5, 3.06), (0.8, 3.44))}
CRITICAL_VALUES_DISPLACEMENT = {"level_shift": ((0.0, 1.15), (0.3, 1.19), (0.5, 1.22), (0.8, 1.24)), "base_2013": ((0.0, 1.47), (0.3, 1.57), (0.5, 1.61), (0.8, 1.73))}


def bases(path, s):
    k = pd.read_parquet(path, columns=["RELEASE", "BASE"]).drop_duplicates()
    mapping = {int(r): int(b) for r, b in zip(k["RELEASE"], k["BASE"])}
    if len(mapping) != len(k) or any(b != (2004 if r <= LAST_RELEASE_BASE_2004 else 2013) for r, b in mapping.items()):
        raise SystemExit("The bases of the releases are not those expected: %s" % mapping)
    base = s["release"].map(mapping)
    if not ((base == 2004) == (s["t"] <= LAST_YEAR_BASE_2004)).all():
        raise SystemExit("The 2004 base does not coincide with the years t up to %d" % LAST_YEAR_BASE_2004)
    t = s.groupby([base.rename("base"), "cell"]).size().unstack("cell").reindex(columns=CELLS)
    t["sequences"] = t.sum(axis=1)
    t["years"] = s.groupby(base)["t"].nunique()
    t["mean_growth"] = s.groupby([base, "t"])["x"].first().groupby(level=0).mean()
    return mapping, t


def sample(s, variant):
    return s[s["t"] > LAST_YEAR_BASE_2004] if variant == "base_2013" else s


def estimate(d, ycol, variant):
    base, Z, y, w, cl, c = dep.design(d)
    if len(y) != len(d):
        raise SystemExit("The design drops observations")
    y = d[ycol].to_numpy().astype(float)
    if variant == "level_shift":
        before = cl <= LAST_YEAR_BASE_2004
        base = np.column_stack([base] + [(c == k) & before for k in CELLS]).astype(float)
    X = np.column_stack([base, Z])
    b, A, S, years, fac = dep.scores(X, y, w, cl)
    K = X.shape[1]
    V = A @ (S.T @ S) @ A * fac
    out = {"b": b[K - 4:], "V": V[K - 4:, K - 4:], "infl": (S @ A)[:, K - 4:], "years": years, "K": K, "n": len(y), "fac": fac}
    if variant == "level_shift":
        out["shifts"], out["se_shifts"] = b[K - 8:K - 4], np.sqrt(np.diag(V)[K - 8:K - 4])
    return out, (X, base, Z, y, w, cl, A)


def leave_one_out(d, ycol, variant):
    years = np.array(sorted(d["t"].unique()))
    r = [estimate(d[d["t"] != a], ycol, variant)[0] for a in years]
    return {"years": years, "b": np.array([q["b"] for q in r]), "V": np.array([q["V"] for q in r]), "K": [q["K"] for q in r]}


def jack(B1, b):
    G = len(B1)
    return (G - 1.0) / G * (B1 - b).T @ (B1 - b)


def holds(t, critical_values):
    passed = [rho for rho, critical_value in critical_values if abs(t) > critical_value]
    return "never" if not passed else "up to %.1f" % max(passed)


def p_wild(mat, v, seed, B):
    X, base, Z, y, w, cl, A = mat
    cf = np.zeros(X.shape[1])
    cf[-4:] = v
    return float(wild(X, np.column_stack([base, Z @ dep.null_space(v)]), y, w, cl, cf, A, np.random.default_rng(seed), B))


def row(variant, outcome, name, v, p, j, p0, j0):
    value, se_year = float(v @ p["b"]), float(np.sqrt(v @ p["V"] @ v))
    t1 = j["b"] @ v
    G = len(t1)
    dev = t1 - value
    se_j = float(np.sqrt((G - 1.0) / G * np.sum(dev ** 2)))
    shares = dev ** 2 / np.sum(dev ** 2)
    i = int(np.argmax(np.abs(dev)))
    se1 = np.sqrt(np.einsum("i,gij,j->g", v, j["V"], v))
    se_max = max(se_year, se_j)
    out = {"variant": variant, "outcome": outcome, "statistic": name, "sequences": p["n"], "years": G, "regressors": p["K"], "estimate": value,
           "se_year": se_year, "ratio_year": value / se_year, "se_jackknife": se_j, "ratio_jackknife": value / se_j,
           "smallest_without_one_year": float(t1.min()), "largest_without_one_year": float(t1.max()), "most_influential_year": int(j["years"][i]), "estimate_without_that_year": float(t1[i]),
           "variance_share_most_influential_year": float(shares[i]), "variance_share_2011": float(shares[j["years"] == 2011].sum()),
           "stable_sign": bool(np.all(np.sign(t1) == np.sign(value))), "smallest_ratio_without_one_year": float(np.min(np.abs(t1 / se1))),
           "largest_se": se_max, "prudent_ratio": value / se_max, "reading": dep.verdict(value / se_max)}
    if variant != "opening":
        s0 = float(v @ p0["b"])
        t0 = j0["b"] @ v
        G0 = len(t0)
        se_j0 = float(np.sqrt((G0 - 1.0) / G0 * np.sum((t0 - s0) ** 2)))
        delta = value - s0
        pos = {int(a): k for k, a in enumerate(j["years"])}
        t1a = np.array([t1[pos[int(a)]] if int(a) in pos else value for a in j0["years"]])
        se_d = float(np.sqrt((G0 - 1.0) / G0 * np.sum((t1a - t0 - delta) ** 2)))
        psi = -(p0["infl"] @ v)
        psi[np.isin(p0["years"], p["years"])] += p["infl"] @ v
        out.update({"opening_estimate": s0, "opening_se_jackknife": se_j0, "displacement": delta, "se_displacement_year": float(np.sqrt(np.sum(psi ** 2) * p0["fac"])),
                    "se_displacement_jackknife": se_d, "ratio_displacement": delta / se_d,
                    "base": "does not depend on the base" if np.sign(value) == np.sign(s0) and abs(delta) <= se_j0 else "depends on the base"})
    return out


def gain(mod, V):
    cl = mod["classes"]["birth-death"]
    f, Pq, d = mod["xm"], mod["Pq"], mod["d"]
    k4 = op.solve(cl["gp"], cl["fall"], d, V * f * f, 2.0)[0]
    k2 = op.solve(cl["gp"], Pq @ cl["fall"], d, Pq @ V @ Pq.T * f * f, 2.0)[0]
    return {"K2/K0": k2 / mod["K0"], "K4/K0": k4 / mod["K0"], "G": k4 / k2}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--core", required=True)
    parser.add_argument("--aggregates", required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("--record", required=True)
    parser.add_argument("--dependence", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--B", type=int, default=999)
    parser.add_argument("--simulated", type=int, default=None)
    args = parser.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    np.set_printoptions(linewidth=220, precision=5, suppress=True)
    for module, digest in DIGESTS:
        if hashlib.sha256(open(module.__file__, "rb").read()).hexdigest() != digest:
            raise SystemExit("An imported script is not the recorded one: %s" % os.path.basename(module.__file__))
    record_opening, record_dependence = json.load(open(args.record)), json.load(open(args.dependence))
    for r in (record_opening, record_dependence):
        if r["simulated"] != args.simulated or r["seed"] != args.seed or r["draws"] != args.B:
            raise SystemExit("A record does not correspond to this run")
    x = p3.growth(args.aggregates)
    core = p3.load_core(args.core, outcomes=args.simulated is None)
    _, s, _ = p3.prepare(core, x)
    tally = {"sequences": int(len(s)), **{k: int(v) for k, v in s.groupby("cell").size().items()}}
    if tally != op.EXPECTED:
        raise SystemExit("The sample does not match that of the opening: %s" % tally)
    mapping, by_base = bases(args.core, s)
    if args.simulated is not None:
        if not (s["income2"].isna().all() and s["s2"].isna().all()):
            raise SystemExit("True outcomes in memory during a run on simulated outcomes")
        op.simulate(s, args.simulated)
        print("RUN ON SIMULATED OUTCOMES, seed %d: no true outcome enters the calculations" % args.simulated)
    else:
        print("EXPLORATORY CHECK ON THE INCOME BASE: true outcomes, after the opening")
    print("Bootstrap seed %d, draws %d" % (args.seed, args.B))
    print("Sample: %d sequences, years t %d-%d; cells %s" % (len(s), s["t"].min(), s["t"].max(), {k: tally[k] for k in CELLS}))
    op.outcomes(s)

    print("\n=== INCOME BASES ===")
    print("Releases on the 2004 base: %s | on the 2013 base: %s" % (sorted(r for r, b in mapping.items() if b == 2004), sorted(r for r, b in mapping.items() if b == 2013)))
    print("Sequences by base and cell; the 2004 base coincides with the years t up to %d" % LAST_YEAR_BASE_2004)
    print(by_base.round(3).to_string())

    print("\n=== THE OPENING AND THE CHECK ON DEPENDENCE ARE RECOVERED ===")
    r0 = op.cell_equation(s, "fall", rng=np.random.default_rng(args.seed), B=args.B)
    rr = record_opening["part_v"]["fall"]
    discrepancies = {"loadings": float(np.max(np.abs(np.array(r0["loadings"]) - np.array(rr["loadings"])))),
                     "covariance": float(np.max(np.abs(np.array(r0["cov"]) - np.array(rr["cov"])))),
                     "p_wild": abs(r0["p_wild"] - rr["p_wild"])}
    mod = {cal: op.load_model(os.path.join(args.models, "model_%s_%d_%d.npz" % (cal, na, T)), 2) for cal, na, T in dep.CALIBRATIONS}
    Pq = mod["liquid"]["Pq"]
    stat = {"primary": np.array([1.0, -1.0, 0.0, 0.0]), "standardised": np.array([1.0, 2.0, -1.0, -2.0]) / 3.0, "model_shares": Pq[0] - Pq[1]}
    discrepancies["weights"] = float(max(np.max(np.abs(v - np.array(record_dependence["weights"][k]))) for k, v in stat.items()))
    results = {}
    for variant in VARIANTS:
        d = sample(s, variant)
        results[variant] = {}
        for outcome in OUTCOMES:
            full, mat = estimate(d, outcome, variant)
            results[variant][outcome] = {"full": full, "mat": mat if outcome == "fall" else None, "without": leave_one_out(d, outcome, variant)}
            results[variant][outcome]["Vj"] = jack(results[variant][outcome]["without"]["b"], full["b"])
    a = results["opening"]
    discrepancies["design_loadings"] = float(max(np.max(np.abs(a[e]["full"]["b"] - np.array(record_opening["part_v"][e]["loadings"]))) for e in OUTCOMES))
    discrepancies["design_covariance"] = float(max(np.max(np.abs(a[e]["full"]["V"] - np.array(record_opening["part_v"][e]["cov"]))) for e in OUTCOMES))
    discrepancies["jackknife"] = float(np.max(np.abs(a["fall"]["Vj"] - np.array(record_dependence["jackknife_covariance"]))))
    rb = op.cell_equation(sample(s, "base_2013"), "fall")
    discrepancies["base_2013"] = float(max(np.max(np.abs(results["base_2013"]["fall"]["full"]["b"] - np.array(rb["loadings"]))), np.max(np.abs(results["base_2013"]["fall"]["full"]["V"] - np.array(rb["cov"])))))
    print("Discrepancies from the record of the opening: loadings %.2e, covariance %.2e, bootstrap p-value %.2e" % (discrepancies["loadings"], discrepancies["covariance"], discrepancies["p_wild"]))
    print("Design rebuilt, four outcomes: loadings %.2e, covariance %.2e | jackknife of the check on dependence %.2e | weights of the statistics %.2e" % (
        discrepancies["design_loadings"], discrepancies["design_covariance"], discrepancies["jackknife"], discrepancies["weights"]))
    print("Years on the 2013 base only: discrepancy from the function of the opening on the same sample %.2e" % discrepancies["base_2013"])
    if max(discrepancies.values()) > 1e-9:
        raise SystemExit("The opening or the check on dependence is not recovered")
    print("Weights of the three statistics on the cells %s:" % ", ".join(CELLS))
    for name, v in stat.items():
        print("   %-15s %s" % (name, np.round(v, 6).tolist()))

    print("\n=== LOADINGS BY CELL (points per 1% of real aggregate labour income; standard error by year, then jackknife) ===")
    for outcome in OUTCOMES:
        for variant in VARIANTS:
            q = results[variant][outcome]
            print("%-9s %-11s sequences %6d years %2d regressors %2d (without one year: %s) | %s" % (
                outcome, variant, q["full"]["n"], len(q["without"]["years"]), q["full"]["K"], sorted(set(q["without"]["K"])),
                " ".join("%8.4f (%.4f; %.4f)" % z for z in zip(q["full"]["b"], np.sqrt(np.diag(q["full"]["V"])), np.sqrt(np.diag(q["Vj"]))))))
        q = results["level_shift"][outcome]["full"]
        print("%-9s level shifts by cell up to %d, points: %s" % (outcome, LAST_YEAR_BASE_2004, " ".join("%8.3f (%.3f)" % z for z in zip(q["shifts"], q["se_shifts"]))))

    rows = []
    for variant in VARIANTS:
        for outcome in OUTCOMES:
            q, q0 = results[variant][outcome], a[outcome]
            for name, v in stat.items():
                r = row(variant, outcome, name, v, q["full"], q["without"], q0["full"], q0["without"])
                if outcome == "fall":
                    r["p_wild"] = p_wild(q["mat"], v, args.seed, args.B)
                    r["holds_at_5_per_cent"] = holds(r["ratio_jackknife"], dep.CRITICAL_VALUES if variant == "opening" else CRITICAL_VALUES[variant])
                    if variant != "opening":
                        r["displacement_beyond_critical"] = holds(r["ratio_displacement"], CRITICAL_VALUES_DISPLACEMENT[variant])
                rows.append(r)
    T2 = pd.DataFrame(rows)
    z = T2[(T2["variant"] == "opening") & (T2["outcome"] == "fall")].merge(pd.DataFrame(record_dependence["statistics"]), on="statistic", suffixes=("", "_record"))
    discrepancies["statistics"] = float(max(np.max(np.abs(z[k] - z[k + "_record"])) for k in ("estimate", "se_year", "se_jackknife", "p_wild")))
    print("\n=== THE STATISTICS ===")
    print("The three statistics of the opening on relative falls are recovered in the record of the check on dependence: discrepancy %.2e" % discrepancies["statistics"])
    if len(z) != 3 or discrepancies["statistics"] > 1e-9:
        raise SystemExit("The statistics of the check on dependence are not recovered")
    for outcome in OUTCOMES:
        print("Outcome: %s" % outcome)
        print(T2[T2["outcome"] == outcome].drop(columns=["outcome", "sequences", "years", "regressors"]).set_index(["variant", "statistic"]).T.to_string())
    print("Simulated 5%% critical values for the ratio with the jackknife standard error, by autocorrelation of the disturbances across years: %s" % {
        k: ", ".join("%.1f: %.2f" % c for c in v) for k, v in {"opening": dep.CRITICAL_VALUES, **CRITICAL_VALUES}.items()})
    print("Simulated 5%% critical values for the ratio of the displacement: %s" % {k: ", ".join("%.1f: %.2f" % c for c in v) for k, v in CRITICAL_VALUES_DISPLACEMENT.items()})

    rows = []
    for variant in VARIANTS:
        for outcome in OUTCOMES:
            q = results[variant][outcome]["without"]
            for g, year in enumerate(q["years"]):
                r = {"variant": variant, "outcome": outcome, "year_left_out": int(year), "regressors": q["K"][g]}
                for i, c in enumerate(CELLS):
                    r["loading_" + c] = float(q["b"][g, i])
                for name, v in stat.items():
                    r[name], r["se_" + name] = float(v @ q["b"][g]), float(np.sqrt(v @ q["V"][g] @ v))
                rows.append(r)
    T1 = pd.DataFrame(rows)
    print("\n=== ESTIMATES LEAVING OUT ONE YEAR AT A TIME, RELATIVE FALLS ===")
    print(T1[T1["outcome"] == "fall"].pivot(index="year_left_out", columns="variant", values=list(stat)).round(4).to_string())

    print("\n=== SMALLEST REMAINING GAP (birth-death class, grid 480, conversion by income, model shares; costs in multiples of K0) ===")
    rows, rows_g = [], []
    for variant in VARIANTS:
        q = results[variant]["fall"]
        if min(np.linalg.eigvalsh(q["full"]["V"]).min(), np.linalg.eigvalsh(q["Vj"]).min()) <= 0:
            raise SystemExit("A covariance matrix is not positive definite: %s" % variant)
        for cal, na, _ in dep.CALIBRATIONS:
            for name, Vc in (("by year", q["full"]["V"]), ("jackknife", q["Vj"])):
                tags = {"variant": variant, "calibration": cal, "grid": na, "covariance": name}
                rows += dep.gap(mod[cal], q["full"]["b"], Vc, tags)
                rows_g.append({**tags, **gain(mod[cal], Vc)})
    T3, T4 = pd.DataFrame(rows), pd.DataFrame(rows_g)
    print(T3.round(4).to_string(index=False))
    z = T3[T3["variant"] == "opening"].merge(pd.DataFrame(record_dependence["gap"]), on=["calibration", "covariance", "set", "radius"], suffixes=("", "_record"))
    discrepancies["gap"] = float(np.max(np.abs(z["smallest_remaining_gap"] - z["smallest_remaining_gap_record"])))
    discrepancies["equalise"] = float(np.max(np.abs(z["equalise"] - z["equalise_record"])))
    print("With the loadings of the opening the gap of the check on dependence is recovered in %d rows: discrepancy on the gap %.2e, on the equalisation %.2e" % (len(z), discrepancies["gap"], discrepancies["equalise"]))
    if len(z) != 16 or max(discrepancies["gap"], discrepancies["equalise"]) > 1e-6:
        raise SystemExit("The gap of the check on dependence is not recovered")
    print("Cost centred on the reference, radius 2, two groups and four cells, and ratio G")
    print(T4.round(4).to_string(index=False))

    print("\n=== DISPLACEMENT OF THE CENTRE AND DISTANCE FROM THE LEAST COSTLY EQUALISATION ===")
    centre_rows, sign_rows = [], []
    for variant in VARIANTS[1:]:
        delta = results[variant]["fall"]["full"]["b"] - a["fall"]["full"]["b"]
        for name, Vc in (("by year", a["fall"]["full"]["V"]), ("jackknife", a["fall"]["Vj"])):
            centre_rows.append({"variant": variant, "opening_covariance": name, "four_cells": float(np.sqrt(delta @ np.linalg.solve(Vc, delta))),
                                "two_groups": float(np.sqrt((Pq @ delta) @ np.linalg.solve(Pq @ Vc @ Pq.T, Pq @ delta)))})
    v = stat["standardised"]
    for cal, _, _ in dep.CALIBRATIONS:
        cl = mod[cal]["classes"]["birth-death"]
        m = float(v @ (cl["fall"] @ (cl["gp"] * (mod[cal]["d"] / float(cl["gp"] @ cl["gp"]))))) / mod[cal]["xm"]
        for variant in VARIANTS:
            r = T2[(T2["variant"] == variant) & (T2["outcome"] == "fall") & (T2["statistic"] == "standardised")].iloc[0]
            sign_rows.append({"calibration": cal, "variant": variant, "contrast_at_least_costly_equalisation": m, "estimate": float(r["estimate"]), "se_jackknife": float(r["se_jackknife"]),
                              "distance_in_standard_errors": (m - float(r["estimate"])) / float(r["se_jackknife"])})
    T5, T6 = pd.DataFrame(centre_rows), pd.DataFrame(sign_rows)
    print("Distance between the loadings of the variant and those of the opening, in the metric of the covariances of the opening")
    print(T5.round(4).to_string(index=False))
    print("Standardised contrast: distance from the least costly equalisation with aggregates only, in jackknife standard errors")
    print(T6.round(4).to_string(index=False))

    tag = "simulated_income_base" if args.simulated is not None else "base"
    os.makedirs(args.out, exist_ok=True)
    R = {"seed": args.seed, "draws": args.B, "simulated": args.simulated, "sample": tally, "last_year_base_2004": LAST_YEAR_BASE_2004, "release_bases": mapping,
         "sequences_by_base": by_base.reset_index().to_dict("records"), "weights": {k: v.tolist() for k, v in stat.items()},
         "critical_values": {"opening": [list(c) for c in dep.CRITICAL_VALUES], **{k: [list(c) for c in v] for k, v in CRITICAL_VALUES.items()}},
         "critical_values_displacement": {k: [list(c) for c in v] for k, v in CRITICAL_VALUES_DISPLACEMENT.items()}, "discrepancies": discrepancies,
         "variants": {variant: {outcome: {"years": q["without"]["years"].tolist(), "regressors": q["full"]["K"], "sequences": q["full"]["n"], "loadings": q["full"]["b"].tolist(),
                                           "covariance_by_year": q["full"]["V"].tolist(), "jackknife_covariance": q["Vj"].tolist(),
                                           **({"shifts": q["full"]["shifts"].tolist(), "se_shifts": q["full"]["se_shifts"].tolist()} if variant == "level_shift" else {})}
                                 for outcome, q in results[variant].items()} for variant in VARIANTS},
         "statistics": T2.to_dict("records"), "leave_one_out": T1.to_dict("records"), "gap": T3.to_dict("records"), "gain": T4.to_dict("records"),
         "centre": T5.to_dict("records"), "sign_only": T6.to_dict("records")}
    json.dump(R, open(os.path.join(args.out, "%s_results.json" % tag), "w"), indent=1, default=float)
    T1.to_csv(os.path.join(args.out, "%s_years.csv" % tag), index=False)
    T2.to_csv(os.path.join(args.out, "%s_statistics.csv" % tag), index=False)
    T3.to_csv(os.path.join(args.out, "%s_gap.csv" % tag), index=False)


if __name__ == "__main__":
    main()
