# CSIT332 Step 4 (Week 4) — Component B Input Collection & Schema Verification Report

**Prepared For:** CSIT332 Step 4 – Component C (Official Course Group 2 / Repo Team Identity: Group 5)  
**Collection Timestamp:** 2026-12-08  
**Source Repository:** `https://github.com/rk4500/CSIT332-Component-B.git` (branch `master`)  
**Repository Commit Hash:** `e40f77c4cd3c553ef4e4b9cafba829c4f054be6f` (`2026-12-08 12:50:36 +0530`)  
**Local Storage Path:** `/Users/akshay/Documents/FLAME/Fifth Sem/ML/codes/Week 4/data/component_b/`

---

## 1. Executive Summary

- **Collection Status:** **COMPLETE (7 / 7 Required Datasets Collected)**
- **Missing Required Files:** **None**
- **Results & Truth Schema Compatibility:** **100% Match** with Week 3 Component C (`Week 3/component_c.py::load_datasets` and `get_truth_subset`)
- **Integrity Verification:** All 28 copied files match the cloned Component B repository byte-for-byte (verified via SHA-256). All 7 datasets contain zero nulls, `auc` and `true_auc` strictly within `[0.0, 1.0]`, exact replicate/repeat/fold counts across all protocols, and verified `repeat_id == 1` reuse of `cv5` folds in `repcv5x10`.
- **Week 1–3 Preservation:** Verified via `git status` that `Week 1/`, `Week 2/`, and `Week 3/` are completely untouched.

---

## 2. Dataset Inventory & Row Counts

All seven required real datasets were copied verbatim from `results/<dataset_id>/` into `Week 4/data/component_b/<dataset_id>/`:

| Dataset Name (`dataset_id`) | Files Downloaded | `results` Rows | Protocol Breakdown (`split80` / `cv5` / `repcv5x10`) | `truth` Rows | `stability` Rows |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `adult` | `results_adult.csv`, `truth_adult.csv`, `stability_adult.csv`, `run_meta_adult.json` | 81,600 | 3,600 / 18,000 / 60,000 | 42 | 6 |
| `bank_marketing` | `results_bank_marketing.csv`, `truth_bank_marketing.csv`, `stability_bank_marketing.csv`, `run_meta_bank_marketing.json` | 81,600 | 3,600 / 18,000 / 60,000 | 42 | 6 |
| `covertype` | `results_covertype.csv`, `truth_covertype.csv`, `stability_covertype.csv`, `run_meta_covertype.json` | 81,600 | 3,600 / 18,000 / 60,000 | 42 | 6 |
| `credit_default` | `results_credit_default.csv`, `truth_credit_default.csv`, `stability_credit_default.csv`, `run_meta_credit_default.json` | 81,600 | 3,600 / 18,000 / 60,000 | 42 | 6 |
| `diabetes130` | `results_diabetes130.csv`, `truth_diabetes130.csv`, `stability_diabetes130.csv`, `run_meta_diabetes130.json` | 81,600 | 3,600 / 18,000 / 60,000 | 42 | 6 |
| `kick` | `results_kick.csv`, `truth_kick.csv`, `stability_kick.csv`, `run_meta_kick.json` | 81,600 | 3,600 / 18,000 / 60,000 | 42 | 6 |
| `magic_gamma` | `results_magic_gamma.csv`, `truth_magic_gamma.csv`, `stability_magic_gamma.csv`, `run_meta_magic_gamma.json` | 81,600 | 3,600 / 18,000 / 60,000 | 42 | 6 |

**Total Collected Rows:** 571,200 `results` rows + 294 `truth` rows + 42 `stability` rows (plus 7 `run_meta_*.json` provenance files).

---

## 3. Schema & Format Validation Against Week 3 Component C

### 3.1 Column Names Comparison

| File Type | Week 3 Reference Schema (`Week 3/data/`) | Component B Real-Data Schema (`Week 4/data/component_b/`) | Status |
| :--- | :--- | :--- | :--- |
| **`results_*.csv`** | `['dataset_id', 'protocol_id', 'n_sub', 'replicate_id', 'classifier_id', 'repeat_id', 'fold_id', 'auc']` | `['dataset_id', 'protocol_id', 'n_sub', 'replicate_id', 'classifier_id', 'repeat_id', 'fold_id', 'auc']` | **Exact Match** |
| **`truth_*.csv`** | `['dataset_id', 'classifier_id', 'n_sub', 'true_auc']` | `['dataset_id', 'classifier_id', 'n_sub', 'true_auc']` | **Exact Match** |
| **`stability_*.csv`** | `['classifier_id', 'mean', 'sd', 'range']` | `['classifier_id', 'mean', 'std', 'range', 'n_fits']` | **Minor Non-Blocking Difference** (`std` vs `sd`, extra `n_fits` column) |

### 3.2 Domain & Integrity Checks

Across all 7 datasets:
- **`classifier_id`:** `['dtree', 'gb', 'knn', 'logreg', 'rf', 'svm']` (exact match).
- **`results` `n_sub`:** `[50, 100, 200, 500, 1000, 2000]` for `split80` and `cv5`; `[50, 100, 200, 500]` for `repcv5x10` (no skipped sample sizes in these 7 datasets).
- **`truth` `n_sub`:** `['50', '100', '200', '500', '1000', '2000', 'asymptotic']` (exact match with `Week 3/component_c.py::get_truth_subset`).
- **Missing Values:** `0` NaN/null values in any column across all CSVs.
- **Replicate / Repeat / Fold Coverage:**
  - `split80`: replicates `1..100`, `repeat_id = 1`, `fold_id = 1` (600 rows per `n_sub`).
  - `cv5`: replicates `1..100`, `repeat_id = 1`, `fold_id = 1..5` (3,000 rows per `n_sub`).
  - `repcv5x10`: replicates `1..50`, `repeat_id = 1..10`, `fold_id = 1..5` (15,000 rows per `n_sub <= 500`), with `repeat_id == 1` verified identical to `cv5` replicates `1..50`.
- **Direct Week 3 Engine Compatibility:** `Week 3/component_c.py::load_datasets()` and `get_truth_subset()` loaded and sliced all 7 datasets cleanly without error.

### 3.3 Missing Files or Schema Mismatches

- **Missing Files:** None for the 7 target datasets (`results_<dataset>.csv`, `truth_<dataset>.csv`, `stability_<dataset>.csv`, and `run_meta_<dataset>.json` are all present).
- **Schema Mismatches:**
  - Zero schema mismatches in `results_*.csv` and `truth_*.csv`.
  - In `stability_*.csv`, Component B names the standard-deviation column `std` (instead of `sd` in `Week 3/data/reference_stability_v2.csv`) and includes an additional `n_fits` column. `Week 3/component_c.py::load_datasets()` loads it without error because no required column check is enforced on stability CSVs, though any Step 4 stability code referencing `sd` should handle `std`.

---

## 4. SHA-256 Checksums of Downloaded Files

| File Path (relative to `Week 4/data/component_b/`) | Size (Bytes) | SHA-256 (Prefix) |
| :--- | :---: | :--- |
| `adult/results_adult.csv` | 3,702,630 | `c001d2dd46e7...` |
| `adult/truth_adult.csv` | 1,486 | `1b95f3915965...` |
| `adult/stability_adult.csv` | 451 | `2bf8a104a689...` |
| `adult/run_meta_adult.json` | 2,061 | `8997915bd701...` |
| `bank_marketing/results_bank_marketing.csv` | 4,569,965 | `581c0aed7fc4...` |
| `bank_marketing/truth_bank_marketing.csv` | 1,867 | `24402f2c80e4...` |
| `bank_marketing/stability_bank_marketing.csv` | 444 | `127b56fffe8c...` |
| `bank_marketing/run_meta_bank_marketing.json` | 2,079 | `08c7e740eacd...` |
| `covertype/results_covertype.csv` | 3,900,892 | `7d99dc4a10f8...` |
| `covertype/truth_covertype.csv` | 1,658 | `a58868d88594...` |
| `covertype/stability_covertype.csv` | 450 | `c2ed4c9415f0...` |
| `covertype/run_meta_covertype.json` | 2,065 | `bd690e0b9df3...` |
| `credit_default/results_credit_default.csv` | 4,349,415 | `340d4a54e10c...` |
| `credit_default/truth_credit_default.csv` | 1,870 | `fff50ede9f7a...` |
| `credit_default/stability_credit_default.csv` | 448 | `6d0080b5781d...` |
| `credit_default/run_meta_credit_default.json` | 2,069 | `93b632a96a8d...` |
| `diabetes130/results_diabetes130.csv` | 4,340,425 | `6dd9a5acc29b...` |
| `diabetes130/truth_diabetes130.csv` | 1,745 | `bd482152af56...` |
| `diabetes130/stability_diabetes130.csv` | 439 | `dde37e314da2...` |
| `diabetes130/run_meta_diabetes130.json` | 2,073 | `774994efbd7e...` |
| `kick/results_kick.csv` | 3,754,449 | `0e0b3105ec3f...` |
| `kick/truth_kick.csv` | 1,444 | `32a2d007c105...` |
| `kick/stability_kick.csv` | 447 | `08f19ac87ee0...` |
| `kick/run_meta_kick.json` | 2,047 | `09284c98a7b2...` |
| `magic_gamma/results_magic_gamma.csv` | 4,389,992 | `92cf5c680bd2...` |
| `magic_gamma/truth_magic_gamma.csv` | 1,741 | `5e1cf4ca43a1...` |
| `magic_gamma/stability_magic_gamma.csv` | 453 | `97df6d593261...` |
| `magic_gamma/run_meta_magic_gamma.json` | 2,060 | `987b6ece815b...` |
