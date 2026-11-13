"""Regenerate the S1 Dataset of PMC13048442 from np.random.seed(42).

Paper: "Technostress, psychosocial safety climate, and worker well-being in automated
manufacturing: A two-wave study", PLOS One 2026, e0345249.
https://doi.org/10.1371/journal.pone.0345249

The supplementary dataset (S1 Dataset, pone.0345249.s001.xlsx, transcribed in technostress_s1.csv)
has 633 rows: 605 Wave-1 rows (items T01-PSC04 and demographics) and 28 Wave-2 rows (V1-V37).
This script regenerates, in one stream of NumPy's legacy RandomState seeded with 42:

  1. the 29 Wave-1 item columns, 29 x 605 = 17,545 cells, as clip(round(normal(mean, sd, 605)))
     one column after another, in sheet order (clipped to 1..5, and to 1..7 for SS01-SS04);
  2. Age band, as a 40-valued integer draw cut into five bands (605 cells);
  3. Gender, JobRole, Tenure and Shift, each np.random.choice(options, 605, p=...) (2,420 cells);
  4. CobotExposure, np.random.randint(0, 7, 605) (605 cells);
and, after a second np.random.seed(42):

  5. V1-V37 of the 28 Wave-2 rows, np.random.randint(1, 6, (28, 37)) (1,036 cells).

Participant_ID (uuid4 strings) and the constant Wave column take no draws and are not claimed.

Run:  python replay.py      (needs only numpy; writes compare.csv; exits non-zero on any mismatch)
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N = 605           # Wave-1 rows
N2, K2 = 28, 37   # Wave-2 rows and V columns

# --- the generating recipe -----------------------------------------------------------------
# (column, mean, sd, upper bound); lower bound is 1 everywhere. Sheet order = draw order.
ITEMS = (
    [(f"T{i:02d}", 3.0, 1.0, 5) for i in range(1, 11)]
    + [(f"IR{i:02d}", 3.5, 0.9, 5) for i in range(1, 7)]
    + [(f"SS{i:02d}", 4.0, 1.2, 7) for i in range(1, 5)]
    + [(f"RO{i:02d}", 3.2, 1.0, 5) for i in range(1, 3)]
    + [(f"DL{i:02d}", 3.8, 0.8, 5) for i in range(1, 4)]
    + [(f"PSC{i:02d}", 3.5, 0.9, 5) for i in range(1, 5)]
)
AGE_BANDS = ["18-24", "25-34", "35-44", "45-54", "55-64"]
CHOICES = [  # (column, options, p), in the order they take draws
    ("Gender", ["Female", "Male", "Other"], [0.35, 0.60, 0.05]),
    ("JobRole", ["Operator", "Technician", "Line Leader", "Engineer"], [0.40, 0.25, 0.20, 0.15]),
    ("Tenure", ["<6 mo", "6–11 mo", "1–3 yr", "3–5 yr", ">5 yr"], [0.10, 0.15, 0.30, 0.25, 0.20]),
    ("Shift", ["Day", "Evening", "Night", "Rotating"], [0.50, 0.15, 0.15, 0.20]),
]

np.random.seed(42)
raw, item = {}, {}
for col, mean, sd, hi in ITEMS:
    raw[col] = np.random.normal(mean, sd, N)                  # the exact draws
    item[col] = np.clip(np.round(raw[col]), 1, hi)            # what the sheet shows
# Age: 40 equally likely integers (randint(18, 58) or randint(0, 40): same words), five bands
# cut after the 5th, 15th, 25th and 35th value. The cut points are read off the data.
age_draw = np.random.randint(0, 40, N)
categ = {"Age": [AGE_BANDS[(int(v) + 5) // 10] for v in age_draw]}
uniforms = {}                                                 # the uniforms behind each choice()
for col, options, p in CHOICES:
    state = np.random.get_state()
    uniforms[col] = np.random.random_sample(N)
    np.random.set_state(state)
    categ[col] = list(np.random.choice(options, N, p=p))
cobot = np.random.randint(0, 7, N)

np.random.seed(42)                                            # reseeded for the Wave-2 block
v_matrix = np.random.randint(1, 6, (N2, K2))

# --- compare with the published dataset ----------------------------------------------------
with open(HERE / "technostress_s1.csv", encoding="utf-8", newline="") as fh:
    rows = list(csv.DictReader(fh))
assert len(rows) == N + N2, len(rows)
wave1, wave2 = rows[:N], rows[N:]
assert all(r["Wave"] == "1" for r in wave1) and all(r["Wave"] == "2" for r in wave2)

header = ["sheet_row", "Participant_ID"]
for col, *_ in ITEMS:
    header += [f"{col}_published", f"{col}_generated", f"{col}_diff"]
for col in ["Age"] + [c for c, _, _ in CHOICES]:
    header += [f"{col}_published", f"{col}_generated", f"{col}_diff"]
header += ["CobotExposure_published", "CobotExposure_generated", "CobotExposure_diff"]
for j in range(1, K2 + 1):
    header += [f"V{j}_published", f"V{j}_generated", f"V{j}_diff"]


def diff(pub, gen):
    d = pub - gen
    return "0" if d == 0 else f"{d:.2e}"


out, tally, clipped = [], {}, 0


def count(kind, ok):
    t = tally.setdefault(kind, [0, 0])
    t[0] += bool(ok)
    t[1] += 1


for i, r in enumerate(wave1):
    row = {"sheet_row": i + 2, "Participant_ID": r["Participant_ID"]}
    for col, mean, sd, hi in ITEMS:
        pub, g = float(r[col]), float(raw[col][i])
        row[f"{col}_published"], row[f"{col}_generated"], row[f"{col}_diff"] = r[col], repr(g), diff(pub, g)
        count("item", pub == item[col][i])
        clipped += int(round(g) != item[col][i])
    for col, vals in categ.items():
        row[f"{col}_published"], row[f"{col}_generated"], row[f"{col}_diff"] = r[col], vals[i], ""
        count("demographic", r[col] == vals[i])
    pub, g = float(r["CobotExposure"]), int(cobot[i])
    row["CobotExposure_published"], row["CobotExposure_generated"] = r["CobotExposure"], repr(float(g))
    row["CobotExposure_diff"] = diff(pub, g)
    count("cobot", pub == g)
    out.append(row)
for i, r in enumerate(wave2):
    row = {"sheet_row": N + i + 2, "Participant_ID": r["Participant_ID"]}
    for j in range(K2):
        pub, g = float(r[f"V{j + 1}"]), int(v_matrix[i, j])
        row[f"V{j + 1}_published"], row[f"V{j + 1}_generated"] = r[f"V{j + 1}"], repr(float(g))
        row[f"V{j + 1}_diff"] = diff(pub, g)
        count("wave2", pub == g)
    out.append(row)

with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, header, restval="")
    w.writeheader()
    w.writerows(out)

# How tightly the data pin down the probabilities p: choice() puts a cut point on the cumulative p
# between the largest uniform of one option and the smallest of the next.
print("cut points: interval the data allow for each cumulative p (the p used is inside it)")
for col, options, p in CHOICES:
    pub = np.array([r[col] for r in wave1])
    cum = np.cumsum(p)
    u = uniforms[col]
    parts = []
    for i in range(len(options) - 1):
        lo = u[np.isin(pub, options[: i + 1])].max()
        hi = u[np.isin(pub, options[i + 1:])].min()
        assert lo < cum[i] <= hi, (col, i, lo, cum[i], hi)
        parts.append(f"({lo:.4f}, {hi:.4f}] holds {cum[i]:.2f}")
    print(f"  {col}: " + "; ".join(parts))
print("Age bands: largest integer draw (0-39) in each band: " + ", ".join(
    f"{b} {max(v for v, g in zip(age_draw, categ['Age']) if g == b)}" for b in AGE_BANDS))
print()

labels = {"item": "Wave-1 item cells (clip(round(normal)))", "demographic": "Age, Gender, JobRole, Tenure, Shift",
          "cobot": "CobotExposure", "wave2": "Wave-2 V1-V37"}
for kind, (ok, n) in tally.items():
    print(f"{labels[kind]}: {ok} of {n} cells reproduced")
print(f"item cells where the draw lies outside the scale and is held at the bound: {clipped}")
ok = sum(v[0] for v in tally.values())
n = sum(v[1] for v in tally.values())
print(f"\n{ok} of {n} published cells reproduced exactly "
      f"(Participant_ID, 633 uuid4 strings, not claimed).")
sys.exit(0 if ok == n else 1)
