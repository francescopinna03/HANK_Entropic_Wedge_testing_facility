import argparse
import os

import numpy as np
import pandas as pd

COLS = ["RELEASE", "YEAR", "PID", "PB100", "PB110", "PB140", "RB080", "STATUS3", "HS060", "HY020", "RB063"]
CELLS = ["without_low", "without_high", "with_low", "with_high"]
SCENARIOS = (0.05, 0.10, 0.20)


def num(s):
    return pd.to_numeric(s, errors="coerce").astype("float64").to_numpy()


def group(h):
    return np.where(h == 2, 1, np.where(h == 1, 0, -1))


def growth(path):
    a = pd.read_csv(path, dtype={"per": str})
    per = pd.PeriodIndex(a["per"], freq="M")
    a["qi"] = per.year * 4 + per.quarter - 1
    q = a.groupby("qi").agg(d1=("d1", "first"), hicp=("hicp", "mean"), n=("u", "size"))
    q = q[q["n"] == 3].copy()
    q["logw"] = 100.0 * np.log(q["d1"] / q["hicp"])
    q["year"] = q.index // 4
    y = q.groupby("year").agg(logw=("logw", "mean"), quarters=("logw", "size"))
    y = y[y["quarters"] == 4]["logw"]
    return pd.Series(y.reindex(y.index + 1).to_numpy() - y.to_numpy(), index=y.index, name="x").dropna()


def load_core(path, outcomes=False):
    core = pd.read_parquet(path, columns=COLS)
    core["HY_KNOWN"] = core["HY020"].notna()
    st = pd.to_numeric(core["STATUS3"], errors="coerce").astype("float64")
    hy = pd.to_numeric(core["HY020"], errors="coerce").astype("float64")
    core["ST_KNOWN"] = st.isin([1, 2, 3])
    if not outcomes:
        last = core["YEAR"] == core["RELEASE"]
        hy = hy.where(~last)
        st = st.where(~last)
    core["HY020"] = hy
    core["STATUS3"] = st
    return core


def sequences(core):
    rel = core["RELEASE"]
    keys = ["RELEASE", "PID"]
    a = core[core["YEAR"] == rel - 2][keys + ["YEAR", "PB100", "PB140", "RB080", "STATUS3", "HS060"]]
    b = core[core["YEAR"] == rel - 1][keys + ["HY020", "STATUS3", "PB100", "PB110"]]
    c = core[core["YEAR"] == rel][keys + ["HY020", "STATUS3", "HY_KNOWN", "ST_KNOWN", "RB063", "PB100", "PB110"]]
    b = b.rename(columns={k: k + "_1" for k in b.columns if k not in keys})
    c = c.rename(columns={k: k + "_2" for k in c.columns if k not in keys})
    p = a.merge(b, on=keys).merge(c, on=keys)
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
        "age": y - born,
        "s0": num(p["STATUS3"]),
        "g": group(num(p["HS060"])),
        "m0": num(p["PB100"]),
        "income1": num(p["HY020_1"]),
        "s1": num(p["STATUS3_1"]),
        "income2": num(p["HY020_2"]),
        "s2": num(p["STATUS3_2"]),
        "income2_known": p["HY_KNOWN_2"].to_numpy().astype(bool),
        "s2_known": p["ST_KNOWN_2"].to_numpy().astype(bool),
        "m1": m1,
        "m2": m2,
        "dist12": 12 * (y2 - y1) + m2 - m1,
        "w": np.nan_to_num(num(p["RB063_2"])),
    })


def selection(t, x):
    return [
        ("sequences of interviews in the same release", pd.Series(True, index=t.index)),
        ("age between 18 and 64 at interview t", t["age"].between(18, 64)),
        ("employed or unemployed at interview t", t["s0"].isin([1, 2])),
        ("known liquidity at interview t", t["g"] >= 0),
        ("known month of interview t", t["m0"].between(1, 12)),
        ("positive income at interview t+1", t["income1"] > 0),
        ("known income at interview t+2", t["income2_known"]),
        ("positive weight RB063", t["w"] > 0),
        ("aggregate income available", t["t"].map(x).notna()),
    ]


def sample(t, x):
    keep = pd.Series(True, index=t.index)
    rows = []
    for name, cond in selection(t, x):
        keep &= cond
        rows.append((name, int(keep.sum())))
    return keep, rows


def bands(s):
    low = np.zeros(len(s), dtype=bool)
    r, w, year = s["income1"].to_numpy(), s["w"].to_numpy(), s["t"].to_numpy()
    for a in np.unique(year):
        i = np.where(year == a)[0]
        o = i[np.argsort(r[i], kind="stable")]
        cum = np.cumsum(w[o]) / w[o].sum()
        cut = r[o][np.searchsorted(cum, 1.0 / 3.0)]
        low[i] = r[i] <= cut
    return low


def cells(s):
    return np.where(s["g"].to_numpy() == 1, np.where(s["low"].to_numpy(), "without_low", "without_high"), np.where(s["low"].to_numpy(), "with_low", "with_high"))


def kish(w):
    w = np.asarray(w, dtype=float)
    return float(w.sum() ** 2 / np.sum(w ** 2)) if len(w) else 0.0


def prepare(core, x):
    t = sequences(core)
    keep, rows = sample(t, x)
    s = t[keep].copy()
    s["x"] = s["t"].map(x)
    s["low"] = bands(s)
    s["cell"] = cells(s)
    return t, s, rows


def counts(args):
    x = growth(args.aggregates)
    core = load_core(args.core, outcomes=False)
    t, s, rows = prepare(core, x)
    print("Outcome values in memory: income at interview t+2 %d, status at interview t+2 %d" % (int(t["income2"].notna().sum()), int(t["s2"].notna().sum())))
    print("Sample selection, number of sequences")
    for name, n in rows:
        print("  %-45s %8d" % (name, n))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    w = s["w"].to_numpy()
    tot = pd.DataFrame(index=CELLS)
    tot["sequences"] = s.groupby("cell").size().reindex(CELLS)
    tot["weighted_share"] = s.groupby("cell")["w"].sum().reindex(CELLS) / w.sum()
    liquidity_group = pd.Series({c: c.split("_")[0] for c in CELLS})
    tot["share_in_group"] = tot["weighted_share"] / tot["weighted_share"].groupby(liquidity_group).transform("sum")
    tot["effective_size"] = pd.Series({c: kish(s.loc[s["cell"] == c, "w"]) for c in CELLS})
    tot["effective_share"] = tot["effective_size"] / tot["effective_size"].sum()
    for v in SCENARIOS:
        tot["scenario_error_%.2f" % v] = v * np.sqrt(0.25 / tot["effective_share"])
    print("Cells, all years")
    print(tot.round(4).to_string())
    print("Sequences in the sample: %d | years t: %d-%d, %d years | effective size of the whole sample %.0f | sum of the four cells %.0f" % (
        len(s), s["t"].min(), s["t"].max(), s["t"].nunique(), kish(w), tot["effective_size"].sum()))
    print("Weighted share of the lower band: all %.4f | without liquidity %.4f | with liquidity %.4f | weighted share without liquidity %.4f" % (
        float(np.sum(w * s["low"]) / w.sum()),
        float(np.sum(w[s["g"] == 1] * s.loc[s["g"] == 1, "low"]) / w[s["g"] == 1].sum()),
        float(np.sum(w[s["g"] == 0] * s.loc[s["g"] == 0, "low"]) / w[s["g"] == 0].sum()),
        float(w[s["g"] == 1].sum() / w.sum())))
    n = s.groupby(["t", "cell"]).size().unstack("cell", fill_value=0).reindex(columns=CELLS)
    sw = s.groupby(["t", "cell"])["w"].sum().unstack("cell", fill_value=0.0).reindex(columns=CELLS)
    q = sw.div(sw.sum(axis=1), axis=0)
    k = s.groupby(["t", "cell"])["w"].apply(kish).unstack("cell", fill_value=0.0).reindex(columns=CELLS)
    by_year = pd.concat([n.add_prefix("sequences_"), q.add_prefix("share_").round(4), k.add_prefix("effective_").round(1)], axis=1)
    by_year.insert(0, "aggregate_growth", x.reindex(by_year.index).round(3))
    by_year.insert(1, "sequences", n.sum(axis=1))
    print("By year t")
    print(by_year.to_string())
    print("Minimum number of sequences by cell and year: %d | minimum effective sample size by cell and year: %.1f" % (int(n.to_numpy().min()), float(k.to_numpy().min())))
    xa = x.reindex(sorted(s["t"].unique()))
    without = xa[~xa.index.isin([2019, 2020])]
    print("Growth of real labour income between year t and year t+1, percentage points: mean %.3f, standard deviation %.3f, sum of squared deviations %.2f, minimum %.3f (t=%d), maximum %.3f (t=%d)" % (
        xa.mean(), xa.std(ddof=1), float(np.sum((xa - xa.mean()) ** 2)), xa.min(), int(xa.idxmin()), xa.max(), int(xa.idxmax())))
    print("Without t=2019 and t=2020: standard deviation %.3f, sum of squared deviations %.2f, years %d" % (without.std(ddof=1), float(np.sum((without - without.mean()) ** 2)), len(without)))
    repeats = s.groupby("pid").size()
    print("Distinct persons: %d | with two sequences: %d | sequences of persons with two sequences: %d (%.1f%%)" % (
        len(repeats), int((repeats == 2).sum()), int(repeats[repeats >= 2].sum()), 100.0 * float(repeats[repeats >= 2].sum()) / len(s)))
    jobs = s[(s["s1"] == 1) & s["m1"].between(1, 12) & s["m2"].between(1, 12) & s["dist12"].between(10, 14) & s["s2_known"]]
    print("Secondary outcome on job loss: employed at interview t+1, known months, distance 10-14 months, known status at interview t+2: %d sequences | by cell %s" % (
        len(jobs), jobs.groupby("cell").size().reindex(CELLS).to_dict()))
    os.makedirs(args.out, exist_ok=True)
    by_year.to_csv(os.path.join(args.tables, "counts_spec3.csv"))
    tot.to_csv(os.path.join(args.tables, "cells_spec3.csv"))
    s[["release", "pid", "t", "g", "low", "cell", "w", "x", "m0", "s0", "age"]].to_parquet(os.path.join(args.out, "skeleton_spec3.parquet"), index=False)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    a = sub.add_parser("counts")
    a.add_argument("--core", required=True)
    a.add_argument("--aggregates", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--tables", default=".")
    args = ap.parse_args()
    counts(args)


if __name__ == "__main__":
    main()
