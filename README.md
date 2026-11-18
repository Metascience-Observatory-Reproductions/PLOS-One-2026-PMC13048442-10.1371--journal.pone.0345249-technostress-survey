# Reproducing data in "Technostress, psychosocial safety climate, and worker well-being in automated manufacturing: A two-wave study" with a random number generator

**Summary**
- All **22,211** values in the S1 Dataset's item, demographic and Wave-2 columns are reproduced exactly by NumPy's legacy generator, seed 42: 17,545 Likert item cells, 3,025 demographic cells, 605 `CobotExposure` cells and 1,036 Wave-2 cells.
- The 29 item columns are `clip(round(normal(mean, sd, 605)))`, one column after another in sheet order, with round parameters (for example `normal(3, 1)` for the ten technostress items).
- The paper presents the dataset as de-identified survey responses from 605 employees. It does not say the values were simulated, apart from one sentence in the Results ("this simulated dataset").
- The paper's tables do not match the dataset: items are uncorrelated (Cronbach's alpha near 0, against 0.87 to 0.91 reported), and the file holds 28 Wave-2 rows against N = 450 in the paper.

## Paper

Elbir U., Mizrak K. C. "Technostress, psychosocial safety climate, and worker well-being in automated manufacturing: A two-wave study." *PLOS One* 2026; 21(4): e0345249.
[doi:10.1371/journal.pone.0345249](https://doi.org/10.1371/journal.pone.0345249) ·
[Europe PMC](https://europepmc.org/article/PMC/PMC13048442).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

The S1 Dataset (`pone.0345249.s001.xlsx`) is described as "De-identified, two-wave dataset used in all analyses (.xlsx)". Its legend adds: "Item-level scores and derived composites for technostress, PSC, job resources, and outcomes; variable descriptions appear on the first worksheet." The Data Availability statement says "All relevant data are within the paper and its Supporting Information files." The workbook has one sheet and no variable descriptions. `technostress_s1.csv` is that sheet, 633 rows by 74 columns, transcribed.

The Methods describe a survey: "At Time 1 (T1), survey responses were obtained from 605 employees, and at Time 2 (T2), a four-week follow-up retained approximately 450 participants", with ethical approval from "the Ethics Committee of Istanbul Bilgi University" and "unique anonymized codes generated for each participant". The sheet has 605 Wave-1 rows (29 item columns, six demographic columns, `Participant_ID`) and 28 Wave-2 rows (columns `V1`-`V37`, nothing else).

The only mention of simulation is in the Results, "Technostress main effects (H1)": "None of the technostress effects reached statistical significance at p < .05 in this simulated dataset."

## Finding

```python
import numpy as np

N = 605                      # Wave-1 rows (employees)
N2, K2 = 28, 37              # Wave-2 rows, columns V1..V37

# (column, mean, sd, upper bound); lower bound is 1. Sheet order = draw order.
ITEMS = (
    [(f"T{i:02d}", 3.0, 1.0, 5) for i in range(1, 11)]        # technostress T01-T10
    + [(f"IR{i:02d}", 3.5, 0.9, 5) for i in range(1, 7)]      # IR01-IR06
    + [(f"SS{i:02d}", 4.0, 1.2, 7) for i in range(1, 5)]      # SS01-SS04, 7-point scale
    + [(f"RO{i:02d}", 3.2, 1.0, 5) for i in range(1, 3)]      # RO01-RO02
    + [(f"DL{i:02d}", 3.8, 0.8, 5) for i in range(1, 4)]      # DL01-DL03
    + [(f"PSC{i:02d}", 3.5, 0.9, 5) for i in range(1, 5)]     # PSC01-PSC04
)
AGE_BANDS = ["18-24", "25-34", "35-44", "45-54", "55-64"]
CHOICES = [  # (column, options, probabilities), in draw order after Age
    ("Gender", ["Female", "Male", "Other"], [0.35, 0.60, 0.05]),
    ("JobRole", ["Operator", "Technician", "Line Leader", "Engineer"], [0.40, 0.25, 0.20, 0.15]),
    ("Tenure", ["<6 mo", "6–11 mo", "1–3 yr", "3–5 yr", ">5 yr"], [0.10, 0.15, 0.30, 0.25, 0.20]),
    ("Shift", ["Day", "Evening", "Night", "Rotating"], [0.50, 0.15, 0.15, 0.20]),
]

np.random.seed(42)
data = {}
for col, mean, sd, hi in ITEMS:                               # 29 item columns, one block of 605 draws each
    data[col] = np.clip(np.round(np.random.normal(mean, sd, N)), 1, hi)
age_draw = np.random.randint(0, 40, N)                        # Age: 40 integers cut into five bands
data["Age"] = [AGE_BANDS[(int(v) + 5) // 10] for v in age_draw]
for col, options, p in CHOICES:                               # Gender, JobRole, Tenure, Shift
    data[col] = list(np.random.choice(options, N, p=p))
data["CobotExposure"] = np.random.randint(0, 7, N)            # CobotExposure, 0..6

np.random.seed(42)                                            # reseeded for the Wave-2 block
v_matrix = np.random.randint(1, 6, (N2, K2))                  # V1..V37 of the 28 Wave-2 rows
for j in range(K2):
    data[f"V{j + 1}"] = v_matrix[:, j]

for col, vals in data.items():                                # print the generated columns
    print(col, list(vals[:5]))
```

- **Item columns, 17,545 of 17,545 cells.** Means and SDs are `T` 3.0 / 1.0, `IR` 3.5 / 0.9, `SS` 4.0 / 1.2, `RO` 3.2 / 1.0, `DL` 3.8 / 0.8, `PSC` 3.5 / 0.9. A draw outside the scale is held at its bound: 1 below, 5 above (7 for the four `SS` items). That happens for 229 cells.
- **Stream positions.** The 29 columns take consecutive blocks of 605 normal draws, `T01` first (draws 0-604) and `PSC04` last (draws 16,940-17,544).
- **Demographics, 3,025 of 3,025.** `Age`, `Gender`, `JobRole`, `Tenure` and `Shift` follow the item columns in the same stream, in sheet order. `replay.py` prints the interval each cumulative probability must lie in; every one is a round number (for example gender 0.35 / 0.60 / 0.05, tenure 0.10 / 0.15 / 0.30 / 0.25 / 0.20).
- **`CobotExposure`, 605 of 605.** Integers 0-6, drawn straight after `Shift`. The paper never mentions this column or `Shift`.
- **Wave 2, 1,036 of 1,036.** `V1`-`V37` of the 28 Wave-2 rows are the first 28 rows of a `randint(1, 6)` matrix from a second `np.random.seed(42)`. The paper reports N = 450 and six named outcome scales, not 37 unnamed columns.

Run `python replay.py` (NumPy only) or `Rscript replay.R` (base R, imitating NumPy). Each regenerates every cell and exits non-zero on any mismatch; `replay.py` also writes `compare.csv`:

    22211 of 22211 published cells reproduced exactly (Participant_ID, 633 uuid4 strings, not claimed).

## Published vs generated values

Wave 1, first three rows and last row. For item columns the generated cell shows the raw draw and, after the arrow, the printed value; `compare.csv` holds all 22,211 pairs.

<table>
<tr><th rowspan="2">Sheet row</th><th colspan="2">T01</th><th colspan="2">T02</th><th colspan="2">IR01</th><th colspan="2">SS01</th><th colspan="2">RO01</th><th colspan="2">DL01</th><th colspan="2">PSC01</th><th colspan="2">Age</th><th colspan="2">Gender</th><th colspan="2">CobotExposure</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>2</td><td>3</td><td>3.497 &rarr; 3</td><td>5</td><td>4.877 &rarr; 5</td><td>5</td><td>4.739 &rarr; 5</td><td>4</td><td>3.523 &rarr; 4</td><td>2</td><td>1.565 &rarr; 2</td><td>3</td><td>3.329 &rarr; 3</td><td>3</td><td>3.283 &rarr; 3</td><td>55-64</td><td>55-64</td><td>Other</td><td>Other</td><td>0</td><td>0</td></tr>
<tr><td>3</td><td>3</td><td>2.862 &rarr; 3</td><td>2</td><td>2.226 &rarr; 2</td><td>4</td><td>4.418 &rarr; 4</td><td>2</td><td>2.339 &rarr; 2</td><td>2</td><td>2.281 &rarr; 2</td><td>5</td><td>4.526 &rarr; 5</td><td>4</td><td>3.906 &rarr; 4</td><td>45-54</td><td>45-54</td><td>Male</td><td>Male</td><td>3</td><td>3</td></tr>
<tr><td>4</td><td>4</td><td>3.648 &rarr; 4</td><td>2</td><td>1.755 &rarr; 2</td><td>3</td><td>3.173 &rarr; 3</td><td>5</td><td>5.185 &rarr; 5</td><td>3</td><td>3.050 &rarr; 3</td><td>4</td><td>4.317 &rarr; 4</td><td>4</td><td>3.740 &rarr; 4</td><td>18-24</td><td>18-24</td><td>Male</td><td>Male</td><td>3</td><td>3</td></tr>
<tr><td>606</td><td>3</td><td>3.413 &rarr; 3</td><td>5</td><td>4.750 &rarr; 5</td><td>3</td><td>3.009 &rarr; 3</td><td>4</td><td>4.146 &rarr; 4</td><td>4</td><td>3.711 &rarr; 4</td><td>4</td><td>3.874 &rarr; 4</td><td>3</td><td>3.041 &rarr; 3</td><td>45-54</td><td>45-54</td><td>Female</td><td>Female</td><td>6</td><td>6</td></tr>
</table>

Wave 2, first two rows and last row (six of the 37 columns, plus `V37`):

<table>
<tr><th rowspan="2">Sheet row</th><th colspan="2">V1</th><th colspan="2">V2</th><th colspan="2">V3</th><th colspan="2">V4</th><th colspan="2">V5</th><th colspan="2">V6</th><th colspan="2">V37</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>607</td><td>4</td><td>4</td><td>5</td><td>5</td><td>3</td><td>3</td><td>5</td><td>5</td><td>5</td><td>5</td><td>2</td><td>2</td><td>3</td><td>3</td></tr>
<tr><td>608</td><td>5</td><td>5</td><td>1</td><td>1</td><td>2</td><td>2</td><td>4</td><td>4</td><td>1</td><td>1</td><td>4</td><td>4</td><td>2</td><td>2</td></tr>
<tr><td>634</td><td>3</td><td>3</td><td>4</td><td>4</td><td>4</td><td>4</td><td>4</td><td>4</td><td>4</td><td>4</td><td>5</td><td>5</td><td>1</td><td>1</td></tr>
</table>

## Supporting observations (`python checks.py`)

1. **Table 3 does not describe the dataset.** The paper's scale means are 2.94-3.09 with SDs 1.02-1.33. The dataset's scale means (average of the items) are 2.99, 3.49, 3.98, 3.21, 3.80 and 3.51, with SDs 0.32-0.70. Supervisory ICT has 243 of 2,420 cells above 5; the others stay within 1-5.
2. **The items are uncorrelated.** Across the 406 item pairs the mean |r| is 0.034 and the largest 0.130. Cronbach's alpha computed from the dataset is -0.04 to 0.03 for the six scales; Table 9 reports 0.866-0.906, which would need mean inter-item r of 0.49-0.77.
3. **Eligibility.** The Methods set "a minimum of six months of tenure in the organization" as an inclusion criterion. The sheet has 64 of 605 rows (10.6%) with tenure "<6 mo".
4. **Missing structure.** The Methods and Tables 11-13 use 24 crews (`CrewID`); Table 1 lists education and organisation. The sheet has no such column. Its `Shift` and `CobotExposure` are not mentioned in the paper.
5. **Wave 2.** 28 rows, not about 450. `V1`-`V37` are uniform over 1-5 (counts 221, 195, 194, 214, 212; SD 1.44) with no outcome names; Table 4's SDs are 1.18-1.24.
6. **Identifiers.** All 633 `Participant_ID` values are distinct, so no code appears in both waves, although the Methods say the codes "enabled matching of Wave 1 and Wave 2 data".

## Technical notes

- NumPy legacy `RandomState`, Mersenne Twister, `np.random.normal` is the polar method with a cached second value. The 29 blocks are one continuous normal stream of 17,545 draws.
- After the last normal, the integer and uniform draws consume raw 32-bit words from the same generator: `Age` words 0-961 (masked rejection over 40 values), `Gender` 962-2,171, `JobRole` 2,172-3,381, `Tenure` 3,382-4,591, `Shift` 4,592-5,801 (each `choice` uses 605 doubles, two words each), `CobotExposure` 5,802-6,502.
- The `Age` draw runs 0-39 and the bands hold draws 0-4, 5-14, 15-24, 25-34 and 35-39 (the largest draw per band is printed by `replay.py`). The authors' own integer range and band edges are not known; this is the equivalent recipe.
- The screen found 25 of the 29 item columns, fitting a free map a + b x draw to each. For 11 of those 25 blocks the fitted map is not round (for example 3.0012 + 0.9844 z for `T02`), and the screen's own kit reproduces 14,551 of its 14,626 claimed values, with 75 more within one unit. Those maps are free fits, not the generating parameters: with the round parameters and the clip above, every one of the 605 rows of every column reproduces. `PSC03` and `PSC04` lie beyond the 16,000 draws the screen indexes; it did not report `IR03` or `DL03`, and we did not establish why.

## Not explained

- **`Participant_ID`** (633 values). Version-4 UUID strings. `random.Random(42).getrandbits(128)` and `RandomState(42).bytes(16)` match none of them (`checks.py`, check 8). They may come from the operating system's entropy, which cannot be replayed.
- **`Wave`** is 1 for the first 605 rows and 2 for the next 28; it takes no draws.
- **Why Tables 3-10 differ from the dataset.** The reported statistics could come from another file, another analysis or another version of the data. We could not tell which.
- **The 28 Wave-2 rows.** They are the first 28 rows of a matrix drawn after reseeding. Whether a larger matrix existed, and why only 28 rows are in the file, is unknown.

## Open checks

- No earlier version (preprint, thesis, conference paper) by the authors was searched for.
- The paper's other statistics (Tables 11-18) need crew and Wave-2 outcome data that S1 does not hold, so they were not recomputed.
- The PDF figures were not compared with the dataset.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access supplementary-spreadsheet screen, 2026-11-11).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | pone.0345249.s001.xlsx [Sheet1], column 'T02' | `np.random.seed(42)`, then `np.random.normal(3.0011730391610434, 0.9844390963782338, 1210)` | — | 605–1209 | 591 of 599 |
| F1B2 | pone.0345249.s001.xlsx [Sheet1], column 'T06' | `np.random.seed(42)`, then `np.random.normal(3.0034189137636385, 0.9911623225480429, 3630)` | — | 3025–3629 | 595 of 601 |
| F1B3 | pone.0345249.s001.xlsx [Sheet1], column 'IR06' | `np.random.seed(42)`, then `np.random.normal(3.5, 0.9, 9680)` | — | 9075–9679 | 603 of 603 |
| F1B4 | pone.0345249.s001.xlsx [Sheet1], column 'SS04' | `np.random.seed(42)`, then `np.random.normal(4, 1.2, 12100)` | — | 11495–12099 | 602 of 602 |
| F1B5 | pone.0345249.s001.xlsx [Sheet1], column 'T10' | `np.random.seed(42)`, then `np.random.normal(2.9926427722913385, 0.9830438684473499, 6050)` | — | 5445–6049 | 587 of 598 |
| F1B6 | pone.0345249.s001.xlsx [Sheet1], column 'IR01' | `np.random.seed(42)`, then `np.random.normal(3.5, 0.9, 6655)` | — | 6050–6654 | 596 of 596 |
| F1B7 | pone.0345249.s001.xlsx [Sheet1], column 'SS01' | `np.random.seed(42)`, then `np.random.normal(4, 1.2, 10285)` | — | 9680–10284 | 604 of 604 |
| F1B8 | pone.0345249.s001.xlsx [Sheet1], column 'SS02' | `np.random.seed(42)`, then `np.random.normal(4, 1.2, 10890)` | — | 10285–10889 | 603 of 603 |
| F1B9 | pone.0345249.s001.xlsx [Sheet1], column 'DL01' | `np.random.seed(42)`, then `np.random.normal(3.8035722949159596, 0.7709074502028591, 13915)` | — | 13310–13914 | 591 of 596 |
| F1B10 | pone.0345249.s001.xlsx [Sheet1], column 'PSC01' | `np.random.seed(42)`, then `np.random.normal(3.4955026825445064, 0.8905768476533765, 15730)` | — | 15125–15729 | 593 of 597 |
| F1B11 | pone.0345249.s001.xlsx [Sheet1], column 'T03' | `np.random.seed(42)`, then `np.random.normal(3, 1, 1815)` | — | 1210–1814 | 595 of 595 |
| F1B12 | pone.0345249.s001.xlsx [Sheet1], column 'IR05' | `np.random.seed(42)`, then `np.random.normal(3.5, 0.9, 9074)` | — | 8470–9073 | 598 of 598 |
| F1B13 | pone.0345249.s001.xlsx [Sheet1], column 'RO01' | `np.random.seed(42)`, then `np.random.normal(3.2, 0.998, 12705)` | — | 12100–12704 | 600 of 600 |
| F1B14 | pone.0345249.s001.xlsx [Sheet1], column 'DL02' | `np.random.seed(42)`, then `np.random.normal(3.782857799436679, 0.7707882252901713, 14519)` | — | 13915–14518 | 580 of 597 |
| F1B15 | pone.0345249.s001.xlsx [Sheet1], column 'T01' | `np.random.seed(42)`, then `np.random.normal(3, 1, 605)` | — | 0–604 | 600 of 600 |
| F1B16 | pone.0345249.s001.xlsx [Sheet1], column 'T07' | `np.random.seed(42)`, then `np.random.normal(3, 1, 4235)` | — | 3630–4234 | 597 of 597 |
| F1B17 | pone.0345249.s001.xlsx [Sheet1], column 'T08' | `np.random.seed(42)`, then `np.random.normal(3, 1, 4840)` | — | 4235–4839 | 599 of 599 |
| F1B18 | pone.0345249.s001.xlsx [Sheet1], column 'IR02' | `np.random.seed(42)`, then `np.random.normal(3.5, 0.9, 7260)` | — | 6655–7259 | 595 of 595 |
| F1B19 | pone.0345249.s001.xlsx [Sheet1], column 'T04' | `np.random.seed(42)`, then `np.random.normal(3, 1, 2420)` | — | 1815–2419 | 596 of 596 |
| F1B20 | pone.0345249.s001.xlsx [Sheet1], column 'T05' | `np.random.seed(42)`, then `np.random.normal(2.9990455890493473, 0.9886419540514346, 3025)` | — | 2420–3024 | 593 of 596 |
| F1B21 | pone.0345249.s001.xlsx [Sheet1], column 'T09' | `np.random.seed(42)`, then `np.random.normal(3, 1, 5445)` | — | 4840–5444 | 596 of 596 |
| F1B22 | pone.0345249.s001.xlsx [Sheet1], column 'IR04' | `np.random.seed(42)`, then `np.random.normal(3.504993062976365, 0.888121416715083, 8470)` | — | 7865–8469 | 590 of 595 |
| F1B23 | pone.0345249.s001.xlsx [Sheet1], column 'SS03' | `np.random.seed(42)`, then `np.random.normal(4, 1.2, 11495)` | — | 10890–11494 | 599 of 599 |
| F1B24 | pone.0345249.s001.xlsx [Sheet1], column 'RO02' | `np.random.seed(42)`, then `np.random.normal(3.198337569517185, 0.974233416336402, 13310)` | — | 12705–13309 | 583 of 596 |
| F1B25 | pone.0345249.s001.xlsx [Sheet1], column 'PSC02' | `np.random.seed(42)`, then `np.random.normal(3.5079827248473263, 0.89004645789493, 16000)` | — | 15730–15999 | 265 of 268 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `technostress_s1.csv` | the S1 Dataset sheet, transcribed (633 rows, 74 columns) |
| `replay.py` | regenerates all 22,211 cells with NumPy, writes `compare.csv`, exits non-zero on any mismatch |
| `replay.R` | the same recipe in base R, imitating NumPy's stream |
| `checks.py` | recomputes the paper's statistics from the dataset and tests the `Participant_ID` values |
| `compare.csv` | published, generated and diff for every reproduced cell |
| `requirements.txt` | `numpy`, `scipy` |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
Rscript replay.R
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding statement). "The author(s) received no specific funding for this work."
