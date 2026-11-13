"""Consistency checks on the S1 Dataset of PMC13048442 that need no generator, except check 8
(which tries two common ways of generating UUIDs and shows they do not give Participant_ID).

Compares the dataset (technostress_s1.csv) with what the paper's tables and text say about it.
Run:  python checks.py       (needs numpy and scipy)
"""
import csv
import itertools
import random
import re
import uuid
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
with open(HERE / "technostress_s1.csv", encoding="utf-8", newline="") as fh:
    rows = list(csv.DictReader(fh))
w1 = [r for r in rows if r["Wave"] == "1"]
w2 = [r for r in rows if r["Wave"] == "2"]

SCALES = {  # paper's scale name -> columns; Table 1 gives the item counts 10, 6, 4, 2, 3, 4
    "Technostress": [f"T{i:02d}" for i in range(1, 11)],
    "IRSS": [f"IR{i:02d}" for i in range(1, 7)],
    "Supervisory ICT": [f"SS{i:02d}" for i in range(1, 5)],
    "Recovery": [f"RO{i:02d}" for i in range(1, 3)],
    "Digital Literacy": [f"DL{i:02d}" for i in range(1, 4)],
    "PSC-4": [f"PSC{i:02d}" for i in range(1, 5)],
}
# Table 3 (Wave 1, N = 605): mean, SD, skewness, excess kurtosis; Table 9: Cronbach's alpha
TABLE3 = {"Technostress": (2.96, 1.02, -0.01, -0.93), "IRSS": (2.94, 1.12, 0.08, -1.06),
          "Supervisory ICT": (3.09, 1.18, -0.09, -1.09), "Recovery": (3.03, 1.33, -0.03, -1.26),
          "Digital Literacy": (2.99, 1.23, 0.00, -1.16), "PSC-4": (2.99, 1.21, 0.03, -1.20)}
TABLE9 = {"Technostress": 0.906, "IRSS": 0.889, "Supervisory ICT": 0.870, "Recovery": 0.870,
          "Digital Literacy": 0.866, "PSC-4": 0.878}
TABLE4_SD = {"PHQ-4": 1.18, "PSS-4": 1.19, "OLBI-4": 1.19, "UWES-3": 1.24, "Safety Behaviors": 1.19}

X = {c: np.array([float(r[c]) for r in w1]) for cols in SCALES.values() for c in cols}
comp = {s: np.mean([X[c] for c in cols], axis=0) for s, cols in SCALES.items()}


def alpha(cols):
    m = np.array([X[c] for c in cols])
    k = len(cols)
    return k / (k - 1) * (1 - m.var(axis=1, ddof=1).sum() / m.sum(axis=0).var(ddof=1))


print("1. Table 3 (Wave 1, N = 605) against the dataset's scale means")
print(f"   {'scale':17s} {'k':>2s}  Table 3 mean/SD/skew/kurt        dataset scale-mean M/SD/skew/kurt     pooled items M/SD")
for s, cols in SCALES.items():
    c = comp[s]
    pooled = np.concatenate([X[k] for k in cols])
    t = TABLE3[s]
    print(f"   {s:17s} {len(cols):2d}  {t[0]:5.2f} {t[1]:5.2f} {t[2]:5.2f} {t[3]:5.2f}"
          f"          {c.mean():5.2f} {c.std(ddof=1):5.2f} {stats.skew(c):5.2f} {stats.kurtosis(c):5.2f}"
          f"          {pooled.mean():5.2f} {pooled.std(ddof=1):5.2f}")
print(f"   N: {len(w1)} Wave-1 rows (Table 3: 605).")

print("\n2. Cronbach's alpha (Table 9) against the dataset")
for s, cols in SCALES.items():
    k = len(cols)
    implied = TABLE9[s] / (k - (k - 1) * TABLE9[s])      # mean inter-item r that gives this alpha
    print(f"   {s:17s} Table 9 {TABLE9[s]:.3f} (implies mean r {implied:.2f})   dataset {alpha(cols):6.3f}")

print("\n3. Inter-item correlations in the dataset")
allr = []
for s, cols in SCALES.items():
    r = [np.corrcoef(X[a], X[b])[0, 1] for a, b in itertools.combinations(cols, 2)]
    allr += r
    print(f"   {s:17s} mean r {np.mean(r):6.3f}   range {min(r):6.3f} to {max(r):6.3f}   ({len(r)} pairs)")
cols29 = [c for cols in SCALES.values() for c in cols]
allpairs = [np.corrcoef(X[a], X[b])[0, 1] for a, b in itertools.combinations(cols29, 2)]
print(f"   all {len(allpairs)} item pairs: mean |r| {np.mean(np.abs(allpairs)):.3f}, largest |r| {np.max(np.abs(allpairs)):.3f}")
n = len(w1)
print(f"   (|r| above {2.576 / np.sqrt(n):.3f} would be significant at p < .01 with n = {n}; "
      f"{sum(abs(r) > 2.576 / np.sqrt(n) for r in allpairs)} of {len(allpairs)} pairs are.)")

print("\n4. Wave 2 (paper: N = 450, six outcome scales named PHQ-4 ... Near-miss)")
V = np.array([[float(r[f"V{j}"]) for j in range(1, 38)] for r in w2])
print(f"   Wave-2 rows in the dataset: {len(w2)}; columns V1-V37 (no outcome names), Wave-1 columns empty")
vals, cnt = np.unique(V, return_counts=True)
print(f"   V1-V37 pooled values {dict(zip(vals.astype(int).tolist(), cnt.tolist()))} (n = {V.size}); "
      f"mean {V.mean():.2f}, SD {V.std(ddof=1):.2f}, excess kurtosis {stats.kurtosis(V.ravel()):.2f}")
print(f"   Table 4 SDs {sorted(set(TABLE4_SD.values()))}; the paper's outcome scales total 20 items "
      f"(4+4+4+3+4+1), V has 37 columns")
ids = [r["Participant_ID"] for r in rows]
print(f"   Participant_ID: {len(set(ids))} distinct values in {len(ids)} rows, none shared between waves "
      f"(Methods: codes 'enabled matching of Wave 1 and Wave 2 data')")

print("\n5. Eligibility and structure against the Methods")
tenure = {}
for r in w1:
    tenure[r["Tenure"]] = tenure.get(r["Tenure"], 0) + 1
print(f"   Tenure counts {tenure}")
print(f"   Inclusion criterion 'a minimum of six months of tenure': {tenure.get('<6 mo', 0)} of {len(w1)} Wave-1 rows "
      f"({100 * tenure.get('<6 mo', 0) / len(w1):.1f}%) have tenure '<6 mo'")
hdr = list(rows[0])
print(f"   Columns present: no crew, line, plant, education or organisation column "
      f"(crew/education/organisation in headers: {[h for h in hdr if re.search('crew|line|plant|educ|organi', h, re.I)]})")
print("   Methods and Tables 11-13 use 24 crews (CrewID) and Table 1 lists education and organisation; "
      "S1 has none of them.")
print(f"   Columns not mentioned in the paper: Shift {sorted({r['Shift'] for r in w1})}, "
      f"CobotExposure {sorted({int(r['CobotExposure']) for r in w1})}")

print("\n6. Response range")
for s, cols in SCALES.items():
    lo, hi = min(X[c].min() for c in cols), max(X[c].max() for c in cols)
    print(f"   {s:17s} min {lo:.0f}  max {hi:.0f}")
ss = np.concatenate([X[c] for c in SCALES["Supervisory ICT"]])
print(f"   Supervisory ICT cells above 5: {int((ss > 5).sum())} of {ss.size}; "
      f"every other scale stays within 1-5")

print("\n7. Demographics (counts)")
for c in ("Age", "Gender", "JobRole", "Shift", "CobotExposure"):
    d = {}
    for r in w1:
        d[r[c]] = d.get(r[c], 0) + 1
    print(f"   {c:14s} {dict(sorted(d.items()))}")

print("\n8. Participant_ID")
pat = all(re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}", i) for i in ids)
print(f"   all {len(ids)} IDs are version-4 UUID strings: {pat}")
rd = random.Random(42)
cand1 = [str(uuid.UUID(int=rd.getrandbits(128), version=4)) for _ in range(len(ids))]
rs = np.random.RandomState(42)
cand2 = [str(uuid.UUID(bytes=bytes(rs.bytes(16)), version=4)) for _ in range(len(ids))]
print(f"   matches with random.Random(42).getrandbits(128): {len(set(ids) & set(cand1))}; "
      f"with RandomState(42).bytes(16): {len(set(ids) & set(cand2))} (of {len(ids)})")
