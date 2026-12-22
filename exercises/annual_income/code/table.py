"""Recompute the reported comparisons from saved results. Standard library only."""
import json
import math
from pathlib import Path
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "outputs")
directory = parser.parse_args().out
names = ("primo terzile", "altri due terzili")
labels = {"apertura": "opening", "salto": "shift up to 2008", "base_2013": "years from 2009"}


def read(name):
    return json.loads((directory / (name + ".json")).read_text(encoding="utf-8"))


def audit(result):
    base = result["pareggio_libero"]
    gap = result["divario_riferimento"]
    solutions = [base]
    assert abs(base["divario"]) < 1e-8
    for name, a in result["insiemi"].items():
        fixed, tie = a["soluzione"], a["soluzione_a_divario_chiuso"]
        solutions += [fixed, tie]
        assert abs(fixed["KL"] / base["KL"] - 1) < 1e-7
        assert abs(tie["divario"]) < 1e-8
        assert abs(fixed["divario"] / gap - a["residuo_non_lineare"]) < 1e-7
        assert abs(tie["KL"] / base["KL"] - 1 - a["costo_in_piu_non_lineare"]) < 1e-9
        assert min(a["moltiplicatori"] + a["moltiplicatori_a_divario_chiuso"]) > 0
        for sol in (fixed, tie):
            l, h, ll, hh = sol["carichi"]
            differences = {"primo terzile": [l-ll], "altri due terzili": [h-hh],
                           "ciascuna fascia": [l-ll, h-hh],
                           "quote comuni": [(l-ll+2*(h-hh))/3]}
            assert max(map(abs, differences[name])) < 1e-7
    if "soglia_90" in result:
        s = result["soglia_90"]
        item = s["soluzione"]
        assert abs(item["KL"]/base["KL"] - 1) < 1e-7
        assert abs(item["divario"]/gap - 0.10) < 1e-7
        assert abs(item["carichi"][1] - item["carichi"][3] - s["non_lineare"]) < 1e-7
        solutions.append(item)
    assert all(r["equilibrio_residuo"] < 1e-9 for r in solutions)
    assert all(r["consumo_aggregato_pp"] < 1e-8 for r in solutions)
    assert all(r["equilibrio_prodotto_pp"] < 1e-7 for r in solutions)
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
        a = [r["insiemi"][key] for key in names]
        nonlin = [v["soluzione"]["divario"]/r["divario_riferimento"] for v in a]
        local = [v["residuo_locale"] for v in a]
        high = [fine["insiemi"][key]["residuo_locale"] for key in names]
        ratio = a[1]["soluzione_a_divario_chiuso"]["KL"]/a[0]["soluzione_a_divario_chiuso"]["KL"]
        vals = r["carichi_pareggio_locale"]
        assert all(vals[k] > vals[k+2] for k in (0, 1))
        ms = [math.sqrt(v["costo_in_piu_locale"]) for v in a]
        print(f"{law:6s} {cal:6s} {pct(nonlin)} {pct(local)} {pct(high)}      {ratio:7.4f}       {ms[0]:5.3f} {ms[1]:5.3f}")
        assert all((pair[1]>pair[0]) == (law=="bd") for pair in (nonlin,local,high))
        assert (ratio > 1) == (law=="bd")
        if law == "two":
            dynamic = read(f"{law}_{cal}_120_40_dynamic")
            audit(dynamic)
            for i, key in enumerate(names):
                alt = dynamic["insiemi"][key]["residuo_non_lineare"]
                assert round(alt*100,2)==round(nonlin[i]*100,2)
        else:
            print("  90% threshold (local, nonlinear)", *(round(r["soglia_90"][k],6) for k in ("locale","non_lineare")))
            print("  Largest discrepancy in output, pp", max(x["equilibrio_prodotto_pp"] for x in sols))
            print("  Largest reclassified mass, pp", max(x["massa_che_attraversa_la_soglia_punti"] for x in sols))
            if cal=="liquid":
                print("  Share of the third cell",r["cell_masses"][2])
                pooled=r["insiemi"]["quote comuni"]
                print("  Loadings of the third cell at fixed cost and at the equalisation", *(pooled[k]["carichi"][2] for k in ("soluzione","soluzione_a_divario_chiuso")))

print("\nSpain. Estimates and jackknife standard errors from the saved aggregate results")
for name, r in read("ECV_extract").items():
    b, V = r["carichi"], r["covarianza_jackknife"]
    def contrast(w):
        estimate = sum(x*y for x,y in zip(w,b))
        variance = sum(w[i]*V[i][j]*w[j] for i in range(4) for j in range(4))
        return f"{estimate:.3f} ({math.sqrt(variance):.3f})"
    print(f"{labels[name]:22s} common weights {contrast([1/3,2/3,-1/3,-2/3])}, band U {contrast([0,1,0,-1])}")
