# Component D — Published Papers Register

**CSIT332 · Principles of Machine Learning · Semester Project**
**Component D · Group 8**
**Members:** Sahil (lead), Jofrey, Aashvi

## Step 4 (final step): merged corpus, agreement and descriptives

**Group 8** (Sahil, Jofrey, Aashvi), joint with Group 3. Full write-up: [`Step4_Component_D_Results.md`](Step4_Component_D_Results.md).

| File | Contents |
|---|---|
| `audit_merged.csv` / `audit_merged.xlsx` | The 107 unique papers (55 + 55 − 3 overlaps by DOI), cleaned for Component C; adds `year`, `observed_gap`, and the source group and original ids |
| `cleaning_log.csv` | Every value changed by the cleaning: from what, to what, why |
| `overlap_comparison.csv` | The three papers both groups coded: field-by-field differences and the agreed final value |
| `agreement_table.csv`, `agreement_detail.csv` | Ten calibration papers, Group 3 vs Group 8, before and after codebook v2 (counts and Cohen's kappa) |
| `descriptive_stats.csv`, `fig_sample_size_gap.png`, `fig_design_by_period.png` | Descriptive statistics on the 107 papers, 2019–2022 vs 2023–2026 |
| `data/group3/` | Group 3's 55-paper table and its two calibration files (inputs, as supplied) |

Run from a fresh clone (Python 3.12):

```
pip install -r requirements.txt
python tools/build_audit_merged.py
python tools/agreement_analysis.py
python tools/descriptive_stats.py
```

The earlier sections below describe Weeks 1–3.

## What this is

This repository contains the Component D literature register for a project studying how often published claims that one classifier "wins" are backed by enough data to be trustworthy. The register captures study sample size, the number of classifiers compared, the reported gap between the winner and runner-up, and whether a significance test was used.

## Inclusion criteria

A paper only made it into the register if **all** of the following held:

1. **Applied study** — uses ML to answer a question in some field (clinical, educational, financial, etc.). Papers proposing a new algorithm were excluded.
2. **Tabular data** — no images, text, or signal data.
3. **Two or more classifiers compared** on the same dataset.
4. **One model explicitly named as best** by the authors.
5. **Sample size reported** somewhere in the paper.
6. **Published in English, 2019 or later**, in a peer-reviewed venue (preprints were excluded even when otherwise strong candidates).

Papers were found via targeted searches using combinations of machine-learning, prediction, and comparison terms ("outperformed," "best performing," "highest AUC"). Weeks 1–2 used PubMed and Europe PMC; the Week 3 additions (2023–2025) came from three scripted Europe PMC queries run on 2026-11-28, restricted to open-access journal articles so every result table could be read. The exact queries are in the workbook's **Search Log** sheet and in `tools/search_candidates.py`.

## Current state at a glance

| Item | Value |
|---|---|
| Papers in the register | **55** (ids 1–5, 7–10, 12–42 from Weeks 1–2; 43–57 new in Week 3) |
| Coding scheme | Codebook v2 (Week 3) |
| Main file | `Component_D_Week3_Paper_Register_v2.xlsx` |
| Calibration file | `Component_D_Week3_10_Paper_Calibration_v2.xlsx` |
| Blank runner-up scores | none — three are `NR` (papers 7, 35, 37) |

## File contents

### Week 1 source workbook

`Component D_Papers.xlsx` — the supplied Week 1 workbook (since removed from the repository; 18 of its rows live on in the Week 2 and Week 3 registers), with three sheets:

| Sheet | Contents |
|---|---|
| **Paper** | One row per paper, 20 rows. Columns: `paper_id`, `citation`, `doi_or_url`, `sample_size`, `n_events`, `prevalence`, `n_classifiers`, `winner`, `winner_score`, `runner_up_score`, `protocol`, `test_reported`, `claim_in_abstract`, `notes` |
| **Rejection Tally** | Candidate papers that were screened but did not qualify, grouped by reason (preprint, full text inaccessible, review/meta-analysis rather than a primary study, no single declared winner, sample size too small or unclear), with the two most common reasons highlighted |
| **Notes on Difficult Fields** | A short account of which columns were genuinely hard to fill in consistently across papers, and the rule applied each time — e.g. what to do when a paper's *declared* winner doesn't match the numerically highest score in its own results table, or when reported prevalence describes data before a resampling step rather than what the models actually saw |

### Week 2 deliverables

- `Component_D_Week2_40_Paper_Register.xlsx` — the extended register with **40 paper rows** and 16 columns. It retains 18 Week 1 entries and adds 22 screened records. The original 14 Week 1 fields are preserved, with `n_classifiers_total` and `gap_metric` added. Supporting sheets include the cover and notes, rejection tally, coding decisions, and source links for the additions.
- `Component_D_Week2_10_Paper_Calibration.xlsx` — a separate coding file for the ten references assigned in `10Papers.docx`. Its coding sheet uses exactly the 14 Week 1 columns.

### Week 3 deliverables (codebook v2)

- `Component_D_Week3_Paper_Register_v2.xlsx` — the full 55-paper register under codebook v2 (`doi`, `winner_tie`, `gap_metric`, `protocol_k`, `ci_individual`, `test_comparison`, `claim_strength`, `search_*`; numeric columns hold a number or `NR`). It holds the 40 Week 2 papers recoded (the 21 blank runner-ups resolved from full-text tables, three remain `NR`: papers 7, 35, 37; `n_classifiers_total` is an integer) plus **15 new 2023–2025 papers (ids 43–57)** found with a Europe PMC search on 2026-11-28 (Group 3 covers 2019–2022). Other sheets: Rejection Tally, **Changes vs Week 2**, **Search Log**, and **Rules I Guessed At**.
- `Component_D_Week3_Search_Candidates.csv` — all 396 candidates the new search returned and what happened to each.
- `Component_D_Week3_10_Paper_Calibration_v2.xlsx` — the ten calibration papers recoded under v2 as a separate file.
- `tools/` — the scripts used to produce the Week 3 workbooks and the search.

### Codebook v2 columns (Week 3 register)

| Column | Rule |
|---|---|
| `paper_id` | Integer; the only identifier |
| `doi` | A DOI, not a URL |
| `sample_size`, `n_events` | Rows actually used to train and evaluate the compared models; positive-class count in that data |
| `prevalence` | `n_events / sample_size` as a proportion to three decimals (stated figure if only that is given) |
| `n_classifiers`, `n_classifiers_total` | Models in the headline comparison; every classifier evaluated anywhere (integers) |
| `winner`, `winner_tie` | Model the abstract names as best; `Y` if tied |
| `gap_metric`, `winner_score`, `runner_up_score` | Metric behind the claim; winner's score; highest competing score on the same metric and table |
| `protocol`, `protocol_k` | holdout / kfold / external / other; k, or the test fraction for holdout |
| `ci_individual`, `test_comparison` | Interval on individual scores; test or interval on the winner–runner-up difference |
| `claim_strength` | strong / hedged / negative |
| `search_db`, `search_query`, `search_date` | Where, how and when the paper was found |
| `notes` | The only free-text column |

Numeric columns hold a number or `NR`, never words or units.

## A note on judgment calls

A few columns required a consistent rule rather than a single "correct" answer:

- **`winner` / `winner_score`** always reflects the paper's *own stated conclusion*, even on the handful of occasions where a different model scored marginally higher in the results table. The point of this register is to capture what was *claimed*, not to re-referee the paper.
- **`runner_up_score`** is `NR` (never guessed, never left blank) when no same-metric second score is reported — this is itself a data point worth tracking. Where the declared winner is numerically below another model (papers 13, 28, 40) the cell holds the higher score, so the gap is negative.
- **`prevalence`** distinguishes cases where the value is genuinely unreported from cases where it describes pre-resampling data (e.g. before SMOTE) and so doesn't reflect what the models were actually trained and evaluated on.
- **Week 2 fields:** `n_classifiers_total` records the reported classifier count, including supplementary material when verified; counts that have not been independently checked against supplements are flagged in the workbook. `gap_metric` identifies the metric used for the winner/runner-up comparison. Runner-up values that could not be recovered are left blank rather than estimated.
- The Week 2 register flags source discrepancies and ambiguous coding decisions in its notes. In particular, it distinguishes a paper's declared winner from the numerically highest score when they differ.

## Status

The Week 1 source workbook contained 20 paper rows (it was superseded and is no longer in the repository). Its supplied rejection tally said 7 accepted, which did not reconcile with those 20 rows; this discrepancy is recorded in the Week 2 workbook rather than silently reconciled. The Week 2 register contains 40 rows (18 retained Week 1 entries plus 22 additions); two Week 1 entries were not carried forward: an arXiv preprint and a record whose traditional-model comparison used a separate cohort. The Week 3 register extends this to 55 rows.

Contributor names are on the Week 3 workbook covers. In Step 4 Group 3's tables were merged with ours and duplicates were removed by DOI (see the top of this file). Still open: supplement classifier counts are unverified; the search query and date are not recorded for the 22 papers added in Week 2 (and the date for papers 1–20); full text was not retrieved for papers 4, 19 and 20; and papers 25, 39 and 42 carry values flagged for re-verification in the register notes.
