import argparse
import csv
import glob
import math
import os
from array import array
from collections import Counter

import numpy as np

FIELDS = ["a0030", "b7040_quintile", "wgt", "c3220"] + ["c3250_%d" % j for j in range(1, 9)] + ["c3251_%d" % j for j in range(1, 11)] + ["c7010"]
SIX = ("BE", "DE", "ES", "FR", "IT", "NL")
QUINTILES = (1, 2, 3, 4, 5)
MAIN_GROUPS = ("without_low", "without_high", "with_low", "with_high", "without", "with", "low", "high", "all")
GROUPS = MAIN_GROUPS + tuple("without_q%d" % k for k in QUINTILES) + tuple("with_q%d" % k for k in QUINTILES)
OUTCOMES = (("down", "fall"), ("up", "rise"))
EXCLUDED = 40
LAST_PUBLISHED = 81
CONTRASTS = {
    "bands_without": {"without_low": 1.0, "without_high": -1.0},
    "bands_with": {"with_low": 1.0, "with_high": -1.0},
    "liquidity_low": {"without_low": 1.0, "with_low": -1.0},
    "liquidity_high": {"without_high": 1.0, "with_high": -1.0},
    "liquidity_equal_shares": {"without_low": 0.4, "without_high": 0.6, "with_low": -0.4, "with_high": -0.6},
    "liquidity_groups": {"without": 1.0, "with": -1.0},
    "composition": {"without": 1.0, "with": -1.0, "without_low": -0.4, "without_high": -0.6, "with_low": 0.4, "with_high": 0.6},
    **{"liquidity_q%d" % k: {"without_q%d" % k: 1.0, "with_q%d" % k: -1.0} for k in QUINTILES},
    "liquidity_equal_quintiles": {**{"without_q%d" % k: 0.2 for k in QUINTILES}, **{"with_q%d" % k: -0.2 for k in QUINTILES}},
}
PUBLISHED = {
    "EA6": {"waves": 77, "without": (12.433066, 12.952596), "with": (7.038415, 10.527501), "all": (8.499681, 11.173322)},
    "EA11": {"waves": 53, "without": (13.471093, 13.825787), "with": (7.518578, 10.914081), "all": (9.207521, 11.723802)},
}
COMPARISON = (
    ("ECV, realised frequencies, absolute direction (lower band: bottom third)", (27.216, 34.505, 22.239, 27.289), (51.022, 32.195, 52.636, 31.889)),
    ("Reference model, liquid calibration (lower band: bottom third)", (15.947, 22.001, 27.625, 33.408), (31.592, 28.921, 26.064, 15.715)),
)


def number(v):
    return float(v) if v != "" else math.nan


def read_files(folder):
    who, countries, inventory, income, liquidity = {}, {}, [], set(), Counter()
    c_who, c_country, c_wave, c_quintile, c_liquid = array("i"), array("i"), array("i"), array("i"), array("i")
    c_weight, c_up, c_down, c_ok = array("d"), array("d"), array("d"), array("b")
    for path in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = csv.reader(f)
            col = {c.strip().lower(): j for j, c in enumerate(next(rows))}
            if not all(c in col for c in FIELDS + ["a0010", "a0020"]):
                inventory.append({"file": os.path.basename(path), "type": "not monthly, not read", "rows": "", "first_wave": "", "last_wave": ""})
                continue
            income |= {c for c in col if c.startswith("b70")}
            ji, jp, jl = col["a0010"], col["a0020"], col["c7010"]
            jj = [col[c] for c in FIELDS]
            n0 = len(c_who)
            for r in rows:
                v = [number(r[j]) for j in jj]
                new_bins = v[12:22]
                p = v[4:12] if any(u != u for u in new_bins) else [new_bins[0] + new_bins[1]] + new_bins[2:8] + [new_bins[8] + new_bins[9]]
                c_who.append(who.setdefault(r[ji], len(who)))
                c_country.append(countries.setdefault(r[jp].strip().upper(), len(countries)))
                c_wave.append(int(v[0]))
                c_quintile.append(int(v[1]) if v[1] == v[1] else 0)
                c_liquid.append(int(v[22]) if v[22] in (0.0, 1.0) else -1)
                c_weight.append(v[2])
                c_ok.append(v[3] == v[3] and abs(sum(p) - 100.0) < 1e-6)
                c_up.append(p[0])
                c_down.append(p[7])
                liquidity[r[jl].strip()] += 1
            t = c_wave[n0:]
            inventory.append({"file": os.path.basename(path), "type": "monthly", "rows": len(t), "first_wave": min(t) if len(t) else "", "last_wave": max(t) if len(t) else ""})
    if not len(c_who):
        raise SystemExit("No monthly file found in %s" % folder)
    D = {"who": np.frombuffer(c_who, dtype=np.intc), "p": np.frombuffer(c_country, dtype=np.intc), "t": np.frombuffer(c_wave, dtype=np.intc),
         "q": np.frombuffer(c_quintile, dtype=np.intc), "l": np.frombuffer(c_liquid, dtype=np.intc), "w": np.frombuffer(c_weight, dtype=np.float64),
         "up": np.frombuffer(c_up, dtype=np.float64), "down": np.frombuffer(c_down, dtype=np.float64), "ok": np.frombuffer(c_ok, dtype=np.int8).astype(bool)}
    return D, countries, inventory, sorted(income), liquidity


def areas(D, countries):
    waves = np.unique(D["t"])
    country_count = {int(t): len(np.unique(D["p"][D["t"] == t])) for t in waves}
    all_waves = np.array([t for t in waves if t != EXCLUDED])
    eleven = np.array([t for t in all_waves if country_count[int(t)] >= 11])
    return (("ES", "Spain", D["p"] == countries.get("ES", -1), all_waves),
            ("EA5", "five original countries without Spain", np.isin(D["p"], [countries[k] for k in SIX if k in countries and k != "ES"]), all_waves),
            ("EA6", "six countries", np.isin(D["p"], [countries[k] for k in SIX if k in countries]), all_waves),
            ("EA11", "eleven countries", np.ones(len(D["p"]), dtype=bool), eleven))


def estimate(D, m):
    i = np.flatnonzero(m)
    in_waves, ti = np.unique(D["t"][i], return_inverse=True)
    respondents, ri = np.unique(D["who"][i], return_inverse=True)
    W, G = len(in_waves), len(respondents)
    w = D["w"][i]
    without, q = D["l"][i] == 0, D["q"][i]
    low = q <= 2
    membership = [without & low, without & ~low, ~without & low, ~without & ~low, without, ~without, low, ~low, np.ones(len(i), dtype=bool)]
    membership += [without & (q == k) for k in QUINTILES] + [~without & (q == k) for k in QUINTILES]
    S = np.array([np.bincount(ti, weights=w * g, minlength=W) for g in membership])
    empty_groups = (S <= 0).any(1)
    if empty_groups[:len(MAIN_GROUPS)].any():
        raise SystemExit("A main group is empty in at least one wave")
    S[empty_groups] = np.nan
    out = {"waves": in_waves, "respondents": G, "answers": [int(g.sum()) for g in membership], "persons": [int(len(np.unique(ri[g]))) for g in membership],
           "minimum_per_wave": [int(np.bincount(ti[g], minlength=W).min()) for g in membership], "share": (S / S[8]).mean(1),
           "low_among_without": float((S[0] / S[4]).mean()), "low_among_with": float((S[2] / S[5]).mean()), "empty": [GROUPS[j] for j in np.flatnonzero(empty_groups)]}
    for k, name in OUTCOMES:
        y = D[k][i]
        M = np.array([np.bincount(ti, weights=w * g * y, minlength=W) for g in membership]) / S
        U = np.column_stack([np.bincount(ri, weights=g * w * (y - M[j][ti]) / (W * S[j][ti]), minlength=G) for j, g in enumerate(membership)])
        out[name] = (M.mean(1), G / (G - 1.0) * U.T @ U)
    return out


def published(D, m):
    out = {}
    for name, g in (("without", D["l"] == 0), ("with", D["l"] == 1), ("all", np.ones(len(m), dtype=bool))):
        i = np.flatnonzero(m & g)
        in_waves, ti = np.unique(D["t"][i], return_inverse=True)
        S = np.bincount(ti, weights=D["w"][i])
        out[name] = tuple(float(np.mean(np.bincount(ti, weights=D["w"][i] * D[k][i]) / S)) for k, _ in OUTCOMES)
        out["waves"] = len(in_waves)
    return out


def write_table(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields)
        for r in rows:
            w.writerow([("%.6g" % r[k]) if isinstance(r[k], float) else r[k] for k in fields])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ces", default=os.path.join(os.environ.get("HANK_DATA", os.path.join(os.path.expanduser("~"), "HANK_data")), "ces"))
    parser.add_argument("--out", default="ces_spec3")
    args = parser.parse_args()
    text_lines = []

    def say(s=""):
        print(s)
        text_lines.append(s)

    D, countries, inventory, income, liquidity = read_files(args.ces)
    waves = np.unique(D["t"])
    say("ECB CES, PART OF THE PROTOCOL \"SPECIFICATION 3\": LEVELS OF PERCEIVED RISK BY CELL")
    say("Levels over the pooled waves only: no time series is computed, printed or written. No microdata leave the folder.")
    say("Monthly files read: %d | rows %d | respondents %d | waves %d-%d (%d) | countries %s" % (
        sum(r["type"] == "monthly" for r in inventory), len(D["t"]), len(np.unique(D["who"])), waves.min(), waves.max(), len(waves), " ".join(sorted(countries))))
    for r in inventory:
        say("   %-40s %-24s rows %-8s waves %s-%s" % (r["file"], r["type"], r["rows"], r["first_wave"], r["last_wave"]))
    say("Check on the headers: income columns in the monthly files: %s" % (", ".join(income) if income else "none"))
    say("   -> %s" % ("only the quintile: the lower band is the two lowest quintiles, as in the protocol" if income == ["b7040_quintile"] else "WARNING: columns other than the quintile; the script still uses the two lowest quintiles"))
    say("Values of c7010 in the files (0 = could not meet an unexpected payment equal to one month of income, 1 = could): %s" % dict(sorted(liquidity.items())))
    say("Missing quintiles: %d | non-positive or missing weights: %d | invalid interval answers (sum other than 100 or missing point forecast): %d" % (
        int((D["q"] < 1).sum()), int((~(D["w"] > 0)).sum()), int((~D["ok"]).sum())))
    say("Wave %d excluded: in question C3251 the intervals were shown in the wrong order (confirmed by the ECB on 18 December 2026). Rows excluded: %d" % (EXCLUDED, int((D["t"] == EXCLUDED).sum())))
    if waves.max() > LAST_PUBLISHED:
        say("WARNING: the files contain waves after wave %d; the check against the published table uses only the waves up to %d" % (LAST_PUBLISHED, LAST_PUBLISHED))

    cells, contrasts = [], []
    for code, name, members, in_waves in areas(D, countries):
        if not members.any() or not len(in_waves):
            say("\n=== %s: no rows ===" % name.upper())
            continue
        inside = members & np.isin(D["t"], in_waves)
        m = inside & D["ok"] & (D["l"] >= 0) & (D["q"] >= 1) & (D["w"] > 0)
        e = estimate(D, m)
        say("\n=== %s (%s): waves %d-%d without wave %d, %d waves ===" % (name.upper(), code, e["waves"].min(), e["waves"].max(), EXCLUDED, len(e["waves"])))
        if code in PUBLISHED:
            pub = published(D, inside & D["ok"] & (D["t"] <= LAST_PUBLISHED))
            reference = PUBLISHED[code]
            discrepancy = max(abs(pub[g][j] - reference[g][j]) for g in ("without", "with", "all") for j in (0, 1))
            say("Check against the table published in the repository (survey_microdata.csv), by liquidity group: waves %d (expected %d), largest discrepancy %.6f -> %s" % (
                pub["waves"], reference["waves"], discrepancy, "IDENTICAL" if discrepancy < 5e-5 and pub["waves"] == reference["waves"] else "NOT IDENTICAL"))
            say("   computed: without %.4f and %.4f | with %.4f and %.4f | all %.4f and %.4f (fall, rise)" % (pub["without"] + pub["with"] + pub["all"]))
            say("   published: without %.4f and %.4f | with %.4f and %.4f | all %.4f and %.4f" % (reference["without"] + reference["with"] + reference["all"]))
        say("Rows in the area and waves %d | with a valid answer %d | also with known liquidity and quintile and positive weight %d | respondents %d" % (int(inside.sum()), int((inside & D["ok"]).sum()), int(m.sum()), e["respondents"]))
        say("Stated probabilities of a fall and of a rise of income of at least 8% in 12 months, in percentage points: mean of the weighted wave means; standard errors clustered by respondent")
        say("   %-12s %9s %11s %12s %7s %8s %7s %9s %7s" % ("group", "answers", "respondents", "minimum/wave", "share", "fall", "(se)", "rise", "(se)"))
        for j, g in enumerate(GROUPS):
            if j == len(MAIN_GROUPS):
                say("   by income quintile, from 1 (the lowest) to 5")
            row = {"area": code, "group": g, "waves": len(e["waves"]), "answers": e["answers"][j], "respondents": e["persons"][j], "minimum_per_wave": e["minimum_per_wave"][j], "share": float(e["share"][j])}
            for _, outcome in OUTCOMES:
                row[outcome], row["se_" + outcome] = float(e[outcome][0][j]), float(np.sqrt(e[outcome][1][j, j]))
            cells.append(row)
            say("   %-12s %9d %11d %12d %7.4f %8.3f %7.3f %9.3f %7.3f" % (g, row["answers"], row["respondents"], row["minimum_per_wave"], row["share"], row["fall"], row["se_fall"], row["rise"], row["se_rise"]))
        if e["empty"]:
            say("WARNING: groups empty in at least one wave, not estimated: %s" % ", ".join(e["empty"]))
        say("Share of the lower band: %.4f among those without liquidity, %.4f among those with it" % (e["low_among_without"], e["low_among_with"]))
        say("Contrasts (estimate, standard error, ratio)")
        for c, coefficients in CONTRASTS.items():
            idx = [GROUPS.index(g) for g in coefficients]
            v = np.array(list(coefficients.values()), dtype=float)
            pieces = []
            for _, outcome in OUTCOMES:
                value_c, se_c = float(v @ e[outcome][0][idx]), float(np.sqrt(v @ e[outcome][1][np.ix_(idx, idx)] @ v))
                contrasts.append({"area": code, "outcome": outcome, "contrast": c, "estimate": value_c, "se": se_c, "ratio": value_c / se_c})
                pieces.append("%s %8.3f (%.3f) %7.2f" % (outcome, value_c, se_c, value_c / se_c))
            say("   %-26s %s" % (c, " | ".join(pieces)))

    say("\nContrasts. bands_without and bands_with: lower band minus upper band, within the liquidity group. liquidity_low and liquidity_high: without minus with, within the band.")
    say("liquidity_equal_shares: without minus with, with the same band shares (0.4 and 0.6) in the two groups. liquidity_groups: without minus with, whole groups. composition: difference between the last two.")
    say("liquidity_q1 to liquidity_q5: without minus with, within each income quintile. liquidity_equal_quintiles: mean of the five.")
    say("The standard errors measure the sampling error of the survey with dependence within respondent. They do not measure variability across waves.")
    say("\nTerms of comparison recorded on 20 December 2026, cells %s; gap = without minus with liquidity" % ", ".join(GROUPS[:4]))
    for name, falls, rises in COMPARISON:
        say("   %-78s falls %s | rises %s" % (name, " ".join("%.1f" % u for u in falls), " ".join("%.1f" % u for u in rises)))
        say("   %-78s gap in falls: lower band %+.2f, upper band %+.2f | in rises: %+.2f, %+.2f" % ("", falls[0] - falls[2], falls[1] - falls[3], rises[0] - rises[2], rises[1] - rises[3]))
    say("The CES asks for the change in the total net income of the household: the comparison is with the absolute direction of the ECV.")

    os.makedirs(args.out, exist_ok=True)
    write_table(os.path.join(args.out, "ces_cells.csv"), ["area", "group", "waves", "answers", "respondents", "minimum_per_wave", "share", "fall", "se_fall", "rise", "se_rise"], cells)
    write_table(os.path.join(args.out, "ces_contrasts.csv"), ["area", "outcome", "contrast", "estimate", "se", "ratio"], contrasts)
    write_table(os.path.join(args.out, "ces_files.csv"), ["file", "type", "rows", "first_wave", "last_wave"], inventory)
    with open(os.path.join(args.out, "ces_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(text_lines) + "\n")
    print("\nWritten to %s: ces_summary.txt, ces_cells.csv, ces_contrasts.csv, ces_files.csv (only means, counts and standard errors)" % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
