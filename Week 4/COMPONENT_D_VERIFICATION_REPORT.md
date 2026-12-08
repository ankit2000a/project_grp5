# CSIT332 Step 4 (Week 4) — Component D Input Collection & Verification Report

**Prepared For:** CSIT332 Step 4 – Component C (Official Course Group 2 / Repo Team Identity: Group 5)  
**Collection Date:** 2026-12-08  
**Source Repository:** `https://github.com/Jaycubic/Component_D_Published_Papers.git`  
**Branch:** `main`  
**Latest Commit Hash:** `420169382e7b7b3e447e6af71ee3f2fd503aedd2` (`2026-12-06 15:41:31 +0530`)  
**Local Storage Path:** `/Users/akshay/Documents/FLAME/Fifth Sem/ML/codes/Week 4/data/component_d/`

---

## 1. Collected Files

| File | Size | Purpose | SHA-256 (Prefix) |
| :--- | :---: | :--- | :--- |
| `audit_merged.csv` | ~85 KB | Merged 107-paper literature table (Groups 3 & 8, deduplicated by DOI) | `9423fda6f9fac6af...` |
| `audit_merged.xlsx` | ~44 KB | Excel workbook (`audit_merged` sheet) | `3257400cd6f3f096...` |
| `cleaning_log.csv` | 445 B | Log of 6 cleaning normalizations applied during merge | `400595f3da2ceee3...` |
| `overlap_comparison.csv` | ~2.5 KB | Field-by-field reconciliation of the 3 overlapping papers | `e8b52e402258dfc5...` |
| `Step4_Component_D_Results.md` | ~8.2 KB | Group 8 & Group 3 Step 4 merge summary and descriptive stats | `45f19686eb60249d...` |
| `README_component_d.md` | ~9.6 KB | Component D repository documentation & Codebook v2 definitions | `5cb6d3a4ddd2efdb...` |

---

## 2. Dataset Verification (`audit_merged.csv`)

- **Dimensions:** **107 rows × 26 columns**
- **Unique `paper_id`:** **107** (integers `1..107`, 0 duplicates)
- **Duplicate Full Rows:** **0**
- **Duplicate DOIs:** **0**
- **Merged Group Provenance (`source_group`):**
  - `G3`: 52 papers (Group 3 unique)
  - `G8`: 52 papers (Group 8 unique)
  - `both`: 3 papers (overlaps reconciled in `overlap_comparison.csv`)
  - Total: $55 + 55 - 3 = 107$ unique papers.

### 2.1 Column Names, Data Types & Null Counts

| Column | Pandas Dtype | Nulls | `NR` Count | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `paper_id` | `int64` | 0 | — | Unique integer ID (`1..107`) |
| `source_group` | `object` | 0 | — | `G3`, `G8`, or `both` |
| `g3_paper_id` | `float64` | 52 | — | Original Group 3 ID (null for G8-only) |
| `g8_paper_id` | `float64` | 52 | — | Original Group 8 ID (null for G3-only) |
| `citation` | `object` | 0 | — | Paper citation string |
| `doi` | `object` | 0 | — | Unique DOI per paper |
| `year` | `int64` | 0 | — | Publication year (`2019..2026`) |
| `sample_size` | `object` | 0 | 1 | `NR` on `paper_id=43`; 106 numeric |
| `n_events` | `object` | 0 | 32 | Positive-class count or `NR` |
| `prevalence` | `object` | 0 | 24 | Proportion or `NR` |
| `n_classifiers` | `int64` | 0 | — | Number of compared classifiers (`2..19`) |
| `winner` | `object` | 0 | — | Declared winning classifier |
| `winner_tie` | `object` | 0 | — | `Y` / `N` |
| `gap_metric` | `object` | 0 | — | `AUC` (99), `accuracy` (6), `other` (2) |
| `winner_score` | `object` | 0 | 1 | `NR` on `paper_id=49`; 106 numeric |
| `runner_up_score` | `object` | 0 | 10 | `NR` on 10 rows; 97 numeric |
| `observed_gap` | `float64` | 10 | — | `winner_score - runner_up_score`; NaN where either is `NR` |
| `protocol` | `object` | 0 | — | `holdout` (69), `kfold` (19), `external` (10), `other` (7), `bootstrap` (1), `nested_cv` (1) |
| `protocol_k` | `object` | 0 | 33 | Split fraction or $k$, or `NR` |
| `ci_individual` | `object` | 0 | — | `Y` / `N` |
| `test_comparison` | `object` | 0 | — | `Y` / `N` |
| `claim_strength` | `object` | 0 | — | `strong` / `hedged` / `negative` |
| `search_db` | `object` | 0 | — | Database name |
| `search_query` | `object` | 0 | — | Search query string |
| `search_date` | `object` | 0 | — | Search date |
| `notes` | `object` | 0 | — | Free-text coder notes |

---

## 3. Readiness for Task 4 Mapping

**Status:** **READY FOR TASK 4** (with explicit indeterminate/non-AUC handling required).

### Key Mapping Breakdown in `audit_merged.csv` (107 papers)
1. **Metric Filtering (`gap_metric`):**
   - `AUC`: **99** papers (eligible for AUC-based calculator mapping)
   - `accuracy`: **6** papers (non-AUC — indeterminate / excluded from AUC power mapping)
   - `other`: **2** papers (including G3 #15 training-set AUC reclassified to `other`)
2. **Numeric Completeness within AUC Papers (99 papers):**
   - Missing `sample_size == 'NR'`: **1** (`paper_id=43`)
   - Missing `winner_score == 'NR'` and `runner_up_score == 'NR'`: **1** (`paper_id=49`)
   - Missing `runner_up_score == 'NR'` only: **8** (`paper_id` 3, 5, 6, 7, 27, 39, 54, 61)
   - **Complete AUC + numeric `sample_size` + `winner_score` + `runner_up_score`:** **89 papers**
3. **Protocol Distribution within the 89-Paper Complete AUC Set:**
   - `holdout`: **61** (maps to `split80` / single-split evaluation)
   - `kfold`: **14** (maps to `cv5` / cross-validation)
   - `nested_cv`: **1** (nested cross-validation; check mapping rule vs `cv5` / `unmappable`)
   - `external`: **8** (external validation — no direct Component B protocol)
   - `other`: **5** (other validation — no direct Component B protocol)
4. **Negative Observed Gaps (`winner_score < runner_up_score`):**
   - **3 papers** (`paper_id=66`: $-0.0100$, `paper_id=80`: $-0.0001$, `paper_id=91`: $-0.0040$) where the paper's abstract-declared winner scored slightly below another model in the results table. Mapping should use `abs(observed_gap)` or explicitly flag negative-gap claims.
