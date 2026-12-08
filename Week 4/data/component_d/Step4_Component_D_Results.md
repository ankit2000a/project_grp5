# Step 4 — Component D (Groups 3 and 8, joint task)

Submitted in Group 8's repository. Group 8: Sahil, Jofrey, Aashvi. Group 3's 55-paper table and calibration files are in `data/group3/`.
Status: **preliminary**. 107 papers, one coding pass each (two for the three overlap papers), no second coder on the merged table.

## 1. The merged table

`audit_merged.csv` / `audit_merged.xlsx` — 107 unique papers (55 + 55 − 3 overlaps, matched by DOI).
Built by `tools/build_audit_merged.py`. New `paper_id` is 1–107 (Group 3's rows first, then Group 8's non-overlap rows);
`source_group` (G3 / G8 / both), `g3_paper_id` and `g8_paper_id` keep the original ids. Added columns: `year` (from the citation) and `observed_gap`.

| Cleaning rule | What changed |
|---|---|
| `gap_metric` → AUC | 5 values (AUROC ×2, ROC-AUC, C-statistic; one "Accuracy" lower-cased) |
| Training-set score | G3 paper 15 ("AUC (training set)", RF 0.998 vs SVM 0.994) → `other`, flagged in notes |
| Numeric columns | already number or `NR` in both inputs; nothing to change |
| `protocol` | already codebook categories in both inputs; nothing to change |
| `observed_gap` | winner − runner-up, empty if either is `NR` (89 papers have a number) |

Every change is in `cleaning_log.csv` (6 rows). Counts for Component C: 89 papers are AUC with a numeric sample size, winner and runner-up;
18 are indeterminate (8 not AUC, 10 with an `NR` score). Of the 89, 76 have a protocol that maps (61 holdout, 14 kfold, 1 nested_cv); 13 are external or other.

Not cleaned, on purpose: G8 paper 53 reports a ten-fold CV AUC on the training portion (testing-set AUC 0.854 is in the notes). It is internal cross-validation, not a resubstitution score, so it stays AUC; flagged here for Group 3's check.

## 2. The three-paper overlap

`overlap_comparison.csv` lists every field where the groups differed or the final value differs from either (14 fields × 3 papers; 22 of the 42 agreed with no change).
Final values were checked against the full texts.

| DOI | Where we differed | Final |
|---|---|---|
| 10.1038/s41598-025-31023-z (G8 #14 / G3 #12; academic performance, n=922) | Metric: accuracy 0.7143 vs 0.7013 (G8) or AUC 0.87 vs 0.86 (G3). Protocol: kfold 5 vs holdout 0.25. Events: NR vs 113 | AUC 0.87 vs 0.86, holdout 0.25, events and prevalence `NR` (3-class target) |
| 10.3389/fmed.2024.1407354 (G8 #37 / G3 #24; AKD in older patients, n=22,005) | Endpoint: G8 coded mortality (0.927, runner-up NR), G3 coded AKD (0.781 vs 0.753) | AKD (the primary outcome): 0.781 vs 0.753, 4,434 events, holdout 0.2, individual CIs Y |
| 10.1186/s12889-025-22419-7 (G8 #46 / G3 #40; pre-diabetes, n=8,277) | Scores: 0.939 vs 0.910 (fold-mean test AUC) or 0.930 vs 0.907 (DeLong table). Protocol: kfold vs other. Events: NR vs 590 | 0.930 vs 0.907, kfold 5, 590 events, CIs Y, test Y |

Both the academic-performance paper (not a clinical outcome) and the pre-diabetes paper's resampled training data are flagged in the notes. The first one's eligibility is a call for the instructor: the inclusion criteria say "any field", so it stays.

## 3. Agreement on the ten calibration papers, before and after codebook v2

`agreement_table.csv` (summary), `agreement_detail.csv` (every comparison). Computed by `tools/agreement_analysis.py`.
Week 2 values are free text, so they were normalised first (counts parsed, "28.5%" read as 0.285, metric and value separated, model names mapped to families);
the rules are in the script header.

| Field | Agreed before (of 10) | Agreed after (of 10) | κ before | κ after |
|---|---|---|---|---|
| sample_size | 9 | 10 | | |
| n_events | 7 | 8 | | |
| prevalence | 6 | 7 | | |
| n_classifiers | 9 | 9 | | |
| winner | 8 | 9 | | |
| winner_score | 8 | 10 | | |
| runner_up_score | 5 | 5 | | |
| gap_metric (new) | — | 10 | | |
| protocol | 6 | 7 | | |
| protocol_k (new) | — | 7 | | |
| test_reported → test_comparison | 9 | 9 | 0.78 | 0.62 |
| claim_in_abstract → claim_strength | 10 | 10 | n/a (always Yes) | 1.00 |
| winner_tie (new) | — | 8 | | 0.41 |
| ci_individual (new) | — | 8 | | 0.55 |

Reading it: v2 raised agreement on the number fields that had been ambiguous (winner_score 8 → 10, sample_size 9 → 10, n_events 7 → 8, winner 8 → 9, prevalence 6 → 7) and made
claim_strength carry information. It did **not** improve `runner_up_score` (5 → 5), the field that matters most for the calculator: Group 3 left `NR` on papers 1, 2, 4 where we found a table value,
and the two groups still picked different runners-up on papers 8 and 9. `protocol` moved only 6 → 7: the rule "the protocol behind the headline scores" still leaves papers 2, 4 and 8 to judgement.
The new tie, CI and test fields agree only moderately (κ 0.41–0.62), mostly on papers 2 and 8 (winner ties) and 4 and 7 (whether a reported CI counts).

Validation against the instructor's Week 3 table of Week 2 raw agreement: sample_size 9, n_events 7, n_classifiers 9, winner 8, winner_score 8, test_reported 9 (κ 0.78) and
claim_in_abstract 10 are reproduced exactly. Three fields differ by one paper: prevalence 6 (instructor 7), runner_up_score 5 (4) and protocol 6 (7). The differences come from rules the
instructor's table does not state (how a blank cell compares with a "not identified" text cell; which protocol counts when two are given — if any mentioned protocol counts, 9 of 10 agree).
Treat our "before" column as accurate to about ±1 paper per field.

## 4. What the literature looks like (107 papers)

`descriptive_stats.csv`, `fig_sample_size_gap.png`, `fig_design_by_period.png`. Period = year in the citation: 34 papers from 2019–2022, 73 from 2023–2026.
P-values are unadjusted and exploratory (Mann–Whitney for numbers, Fisher exact for shares); with 34 vs 73 papers only large changes are detectable.

| Statistic | All 107 | 2019–2022 | 2023–2026 | p |
|---|---|---|---|---|
| Sample size: median (Q1–Q3) | 2,492 (708–7,777), 106 reported | 3,597 (622–9,894) | 2,346 (768–7,389) | 0.41 |
| Share below 500 / below 1,000 | 18.9% / 34.0% | 24.2% / 30.3% | 16.4% / 35.6% | |
| Models compared: median (Q1–Q3; range) | 6 (5–7; 2–19) | 5.5 | 6 | 0.10 |
| Protocol: holdout | 64.5% | 58.8% | 67.1% | 0.52 |
| Protocol: kfold | 17.8% | 11.8% | 20.5% | 0.42 |
| Protocol: external / other / bootstrap / nested_cv | 9.3% / 6.5% / 0.9% / 0.9% | 14.7% / 11.8% / 0 / 2.9% | 6.8% / 4.1% / 1.4% / 0 | |
| Test or interval on the winner–runner-up difference | 16.8% | 14.7% | 17.8% | 0.79 |
| Intervals on individual models only | 31.8% | 41.2% | 27.4% | 0.18 |
| Neither | 51.4% | 44.1% | 54.8% | |
| Claims: strong / hedged / negative | 83.2% / 15.0% / 1.9% | 67.6% / 26.5% / 5.9% | 90.4% / 9.6% / 0% | 0.005 (strong), 0.04 (hedged) |
| AUC papers with a gap (n) | 90 | 29 | 61 | |
| Observed gap: median (Q1–Q3) | 0.010 (0.005–0.029) | 0.010 | 0.010 | 0.53 |
| Gap below 0.02 | 62.2% | 58.6% | 63.9% | |

Headlines: about two-thirds of papers use a single holdout split; only one in six tests or bounds the difference between the two best models; and in six of ten AUC papers the winner's margin is under 0.02.
Between 2019–2022 and 2023–2026 the one clear change is language: claims became more confident (strong 68% → 90%, hedged 26% → 10%).
The rest — sample size, number of models, protocol, statistical support, gap — shows no detectable change.
Caveats: the period split follows how the two groups divided the search, so the older papers also come from Weeks 1–2 searches by different methods; the 89-paper subset is what Component C can map; 107 is a sample of open-access, English, tabular-data studies, not the literature.
The gap median is on the *declared* winner against the runner-up, so it includes 3 papers (13, 28, 40 in Group 8's numbering) where the declared winner scored below another model.

## 5. How to reproduce

```
pip install -r requirements.txt
python tools/build_audit_merged.py     # audit_merged.csv/.xlsx, cleaning_log.csv, overlap_comparison.csv
python tools/agreement_analysis.py     # agreement_table.csv, agreement_detail.csv
python tools/descriptive_stats.py      # descriptive_stats.csv, two figures
```

Python 3.12; numpy 1.26.4, scipy 1.16.0, matplotlib 3.9.2, openpyxl 3.1.2. Scripts use paths relative to the repository; no machine-specific paths.
