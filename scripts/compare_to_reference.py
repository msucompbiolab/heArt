#!/usr/bin/env python3
"""Compare a run with the reference trace of the same case.

    python3 scripts/compare_to_reference.py baseline <OUT>/fch_case03_v13s2-base/output_PV.csv [N]

Prints, for the last complete beat of the reference, the quantities of Table 2 of the paper
from both traces, and the largest difference between the two traces over all complete
reference beats. With N, only the first N beats are compared (for a run that is still in
progress or was stopped early). Exit status 0 when every Table 2 quantity agrees to the precision printed
in the paper. Standard library only.
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MMHG = 0.00750062          # Pa -> mmHg
BEAT_MS = 800.0
# quantity -> number of decimals printed in Table 2
TABLE2 = [("LV peak pressure [mmHg]", 0), ("LV EF [%]", 0), ("LV EDV [mL]", 0), ("LV ESV [mL]", 0),
          ("LV SV [mL]", 0), ("RV peak pressure [mmHg]", 1), ("RV EF [%]", 0), ("RV EDV [mL]", 0),
          ("RV ESV [mL]", 0), ("RV SV [mL]", 0), ("Cardiac output [L/min]", 1),
          ("Systemic systolic pressure [mmHg]", 0), ("Systemic diastolic pressure [mmHg]", 0),
          ("Mean pulmonary pressure [mmHg]", 1)]


def beats(path):
    """Complete beats of a trace: the column t restarts at each cycle."""
    rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(path))]
    cyc = [[]]
    for i, r in enumerate(rows):
        if i and r["t"] < rows[i - 1]["t"]:
            cyc.append([])
        cyc[-1].append(r)
    return [c for c in cyc if c and c[-1]["t"] > BEAT_MS - 10.0]


def tmean(t, y):
    return sum(0.5 * (y[i] + y[i - 1]) * (t[i] - t[i - 1]) for i in range(1, len(t))) / (t[-1] - t[0])


def metrics(c, cl):
    m = {}
    t = [r["t"] for r in c]
    for ch in ("LV", "RV"):
        v = [r["V_" + ch] for r in c]
        m[f"{ch} EDV [mL]"], m[f"{ch} ESV [mL]"] = max(v), min(v)
        m[f"{ch} SV [mL]"] = max(v) - min(v)
        m[f"{ch} EF [%]"] = 100.0 * (max(v) - min(v)) / max(v)
        m[f"{ch} peak pressure [mmHg]"] = max(r["P_" + ch] for r in c) * MMHG
    psa = [(r["V_sa"] - cl["Vsa0"]) / cl["Csa"] * MMHG for r in c]
    ppa = [(r["V_pa"] - cl["Vpa0"]) / cl["Cpa"] * MMHG for r in c]
    m["Systemic systolic pressure [mmHg]"], m["Systemic diastolic pressure [mmHg]"] = max(psa), min(psa)
    m["Mean pulmonary pressure [mmHg]"] = tmean(t, ppa)
    m["Cardiac output [L/min]"] = m["LV SV [mL]"] * 60.0 / BEAT_MS
    return m


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    case, new_path = sys.argv[1], sys.argv[2]
    cl = json.load(open(ROOT / "inputs" / "circulation" / f"{case}_params.json"))["closedloopparam"]
    ref, new = beats(ROOT / "reference" / case / "output_PV.csv"), beats(new_path)
    n = min(len(ref), int(sys.argv[3])) if len(sys.argv) == 4 else len(ref)
    ref = ref[:n]
    print(f"case {case}: comparing {n} beat(s); this run has {len(new)} complete")
    if len(new) < n:
        print(f"FAIL: the run has fewer than {n} complete beats")
        return 1
    a, b = metrics(ref[n - 1], cl), metrics(new[n - 1], cl)
    ok = True
    print(f"\nbeat {n}:  {'quantity':<36}{'reference':>12}{'this run':>12}")
    for key, nd in TABLE2:
        same = f"{a[key]:.{nd}f}" == f"{b[key]:.{nd}f}"
        ok &= same
        print(f"  {'ok  ' if same else 'DIFF'}  {key:<36}{a[key]:>12.{nd + 2}f}{b[key]:>12.{nd + 2}f}")
    worst = {}
    for cr, cn in zip(ref, new[:n]):
        if len(cr) != len(cn):
            print(f"\nnote: a beat has {len(cr)} reference rows and {len(cn)} rows in this run "
                  "(different time-step history); row-wise differences skipped for it")
            continue
        for r, s in zip(cr, cn):
            for k in r:
                if k[0] in "VP":
                    d = abs(r[k] - s[k]) * (MMHG if k[0] == "P" else 1.0)
                    worst[k[0]] = max(worst.get(k[0], 0.0), d)
    if worst:
        print(f"\nlargest difference over beats 1-{n}: volumes {worst.get('V', 0):.3e} mL, "
              f"chamber pressures {worst.get('P', 0):.3e} mmHg")
    print("\nPASS" if ok else "\nFAIL: a Table 2 quantity differs at printed precision")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
