"""Recompute the reported comparisons from saved results. Standard library only."""
import json
import math
from pathlib import Path
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "outputs")
directory = parser.parse_args().out
names = ("bottom third", "upper two thirds")
labels = {"opening": "opening", "level_shift": "shift up to 2008", "base_2013": "years from 2009"}


def read(name):
    return json.loads((directory / (name + ".json")).read_text(encoding="utf-8"))


def audit(result):
    base = result["unrestricted_equalisation"]
    gap = result["reference_gap"]
    solutions = [base]
    assert abs(base["gap"]) < 1e-8
    for name, a in result["restrictions"].items():
        fixed, tie = a["solution"], a["solution_gap_closed"]
        solutions += [fixed, tie]
        assert abs(fixed["KL"] / base["KL"] - 1) < 1e-7
        assert abs(tie["gap"]) < 1e-8
        assert abs(fixed["gap"] / gap - a["remaining_share_nonlinear"]) < 1e-7
        assert abs(tie["KL"] / base["KL"] - 1 - a["additional_cost_nonlinear"]) < 1e-9
        assert min(a["multipliers"] + a["multipliers_gap_closed"]) > 0
        for sol in (fixed, tie):
            l, h, ll, hh = sol["loadings"]
            differences = {"bottom third": [l-ll], "upper two thirds": [h-hh],
                           "each band": [l-ll, h-hh],
                           "common weights": [(l-ll+2*(h-hh))/3]}
            assert max(map(abs, differences[name])) < 1e-7
    if "threshold_90" in result:
        s = result["threshold_90"]
        item = s["solution"]
        assert abs(item["KL"]/base["KL"] - 1) < 1e-7
        assert abs(item["gap"]/gap - 0.10) < 1e-7
        assert abs(item["loadings"][1] - item["loadings"][3] - s["nonlinear"]) < 1e-7
        solutions.append(item)
    assert all(r["equilibrium_residual"] < 1e-9 for r in solutions)
    assert all(r["aggregate_consumption_pp"] < 1e-8 for r in solutions)
    assert all(r["equilibrium_output_pp"] < 1e-7 for r in solutions)
    assert all(r.get("minimum_rate", r.get("minimum_multiplier")) > 0 for r in solutions)
    return solutions


def pct(pair):
    return " ".join(f"{100*x:8.4f}" for x in pair)


print("              Remaining share of the initial gap, in %. L = bottom third, U = upper two thirds")
print("                nonlinear 120×40   local 120×40     local 480×64       KL(U)/KL(L)     local m/s")
print("class  cal.          L        U         L        U         L        U    equalisation        L      U")
for law in ("bd", "two"):
    for cal in ("liquid", "total"):
        r = read(f"{law}_{cal}_120_40")
        fine = read(f"{law}_{cal}_480_64_local")
        sols = audit(r)
        a = [r["restrictions"][key] for key in names]
        nonlin = [v["solution"]["gap"]/r["reference_gap"] for v in a]
        local = [v["remaining_share_local"] for v in a]
        high = [fine["restrictions"][key]["remaining_share_local"] for key in names]
        ratio = a[1]["solution_gap_closed"]["KL"]/a[0]["solution_gap_closed"]["KL"]
        vals = r["loadings_local_equalisation"]
        assert all(vals[k] > vals[k+2] for k in (0, 1))
        ms = [math.sqrt(v["additional_cost_local"]) for v in a]
        print(f"{law:6s} {cal:6s} {pct(nonlin)} {pct(local)} {pct(high)}      {ratio:7.4f}       {ms[0]:5.3f} {ms[1]:5.3f}")
        assert all((pair[1]>pair[0]) == (law=="bd") for pair in (nonlin,local,high))
        assert (ratio > 1) == (law=="bd")
        if law == "two":
            dynamic = read(f"{law}_{cal}_120_40_dynamic")
            audit(dynamic)
            for i, key in enumerate(names):
                alt = dynamic["restrictions"][key]["remaining_share_nonlinear"]
                assert round(alt*100,2)==round(nonlin[i]*100,2)
        else:
            print("  90% threshold (local, nonlinear)", *(round(r["threshold_90"][k],6) for k in ("local","nonlinear")))
            print("  Largest discrepancy in output, pp", max(x["equilibrium_output_pp"] for x in sols))
            print("  Largest reclassified mass, pp", max(x["reclassified_mass_pp"] for x in sols))
            if cal=="liquid":
                print("  Share of the third cell",r["cell_masses"][2])
                pooled=r["restrictions"]["common weights"]
                print("  Loadings of the third cell at fixed cost and at the equalisation", *(pooled[k]["loadings"][2] for k in ("solution","solution_gap_closed")))

for cal in ("liquid", "total"):
    coarse, fine = (read(f"free_{cal}_{grid}_local") for grid in ("120_40", "480_64"))
    local, high = ([r["restrictions"][key]["remaining_share_local"] for key in names] for r in (coarse, fine))
    ms = [math.sqrt(coarse["restrictions"][key]["additional_cost_local"]) for key in names]
    print(f"{'free':6s} {cal:6s} {'':17s} {pct(local)} {pct(high)} {'':20s} {ms[0]:5.3f} {ms[1]:5.3f}")
    assert all(pair[1] > pair[0] for pair in (local, high))

print("\n              Linearised problem, 120×40: m and s by band")
print("class  cal.        m(L)    s(L)    m(U)    s(U)")
for law in ("bd", "two", "free"):
    for cal in ("liquid", "total"):
        r = read(f"{law}_{cal}_120_40" + ("_local" if law == "free" else ""))
        x = r["loadings_local_equalisation"]
        m = [x[0]-x[2], x[1]-x[3]]
        s = [m[i]/math.sqrt(r["restrictions"][key]["additional_cost_local"]) for i, key in enumerate(names)]
        print(f"{law:6s} {cal:6s} {m[0]:7.3f} {s[0]:7.3f} {m[1]:7.3f} {s[1]:7.3f}")

print("\n              Nonlinear problem, 480×64: remaining share of the initial gap, in %")
print("class  cal.          L        U    KL(U)/KL(L)")
for law in ("bd", "two"):
    for cal in ("liquid", "total"):
        r = read(f"{law}_{cal}_480_64")
        audit(r)
        a = [r["restrictions"][key] for key in names]
        nonlin = [v["solution"]["gap"]/r["reference_gap"] for v in a]
        ratio = a[1]["solution_gap_closed"]["KL"]/a[0]["solution_gap_closed"]["KL"]
        print(f"{law:6s} {cal:6s} {pct(nonlin)}      {ratio:7.4f}")
        assert (nonlin[1] > nonlin[0]) == (law == "bd") and (ratio > 1) == (law == "bd")

print("\nSpain. Estimates and jackknife standard errors from the saved aggregate results")
for name, r in read("ECV_extract").items():
    b, V = r["loadings"], r["jackknife_covariance"]
    def contrast(w):
        estimate = sum(x*y for x,y in zip(w,b))
        variance = sum(w[i]*V[i][j]*w[j] for i in range(4) for j in range(4))
        return f"{estimate:.3f} ({math.sqrt(variance):.3f})"
    print(f"{labels[name]:22s} common weights {contrast([1/3,2/3,-1/3,-2/3])}, band U {contrast([0,1,0,-1])}")
