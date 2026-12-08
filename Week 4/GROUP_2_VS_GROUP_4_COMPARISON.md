# CSIT332 Step 4 — Component C: Independent Comparison (Official Group 2 vs. Official Group 4)

**Comparison Date:** 2026-12-08  
**Group 2 Repository:** `https://github.com/ankit2000a/project_grp5.git` (branch `main`, commit `b7133a6d581c59815a562179c5e58d7439ccf3da`)  
**Group 4 Repository:** `https://github.com/palakrajput16/component-c.git` (branch `main`, commit `c0216e951432b5e28b216df5ae8dc2bca0672c3e`, `2026-12-07 20:12:33 +0530`)  
**Structured Comparison CSV:** [`Week 4/outputs/group_2_vs_group_4_comparison.csv`](outputs/group_2_vs_group_4_comparison.csv)

---

## 1. Executive Summary

### Where Both Groups Agree
1. **Identical Raw Inputs:** All 7 Component B real-dataset `results_*.csv` and `truth_*.csv` files and Component D's `audit_merged.csv` (107 papers) are **100% byte-identical** (identical SHA-256 checksums) between Group 2 and Group 4.
2. **Identical Headline Literature Verdict:**
   - **76 mapped papers** + **31 indeterminate** (18 ineligible + 13 indeterminate protocols).
   - **@0.70:** **49 / 76** unreliable (**64.5%**, 95% Wilson CI: **53.3% – 74.3%**)
   - **@0.80 (primary):** **60 / 76** unreliable (**78.9%**, 95% Wilson CI: **68.5% – 86.6%**)
   - **@0.90:** **67 / 76** unreliable (**88.2%**, 95% Wilson CI: **79.0% – 93.6%**)
   - **Zero** per-paper verdict disagreements across all 76 mapped papers.
3. **Identical `kfold` Nadeau–Bengio Power:** Across all 14 mapped `kfold` papers, `nb_power_kfold` agrees to 4 decimal places (`max_abs_diff = 0.000044`, `mean_abs_diff = 0.000036`, pure rounding).
4. **Identical Orientation Table (`Gap [0.02, 0.05)`):** Both groups match the professor's reference table across all 16 cells.

### Where Results Differ
1. **Task 1 (`ties_excluded`):** Group 4 excludes **296** empirical-winner ties across the 112 `(dataset, protocol, n)` cells (mostly `split80` at $n=50$ where 10 test rows create discrete AUC steps), whereas Group 2 retains all replicates and breaks ties lexicographically.
2. **Task 2 & Task 3 (1 exact truth-tie cell at $n=100$):** Group 2 excludes 1 exact truth-tie cell (`true_gap == 0` at $n=100$, giving `62,900` weighted observations in `split80`/`cv5` and `17` cells in `[0, 0.01)` at $n=100$), whereas Group 4 retains it (`63,000` observations, `18` cells).
3. **Task 3 Logistic Regression Coefficients:** Differ slightly (`|Δ| ≤ 0.75` on `cv5` gap slope) due to the 1 truth-tie cell and solver tolerance, producing a negligible `mean_abs_diff = 0.000152` (`max = 0.000958`) in Task 4 paper reliability estimates.

### Which Differences Matter Scientifically
- **None of the differences alter any scientific conclusion, threshold, or paper verdict.**
- The only genuine methodological difference is **Task 1 tie handling** (excluding empirical ties vs. lexicographical tie-breaking), which reflects each group's assigned Week 3 Task 0 rule (Group 4 was assigned tie-exclusion in Week 3). Both groups' results are internally consistent and defensible.

---

## 2. Detailed Task-by-Task Comparison

### Task 1 — Real-Data Performance (`cv5` Cross-Dataset Summary)

| $n$ | Metric | Group 2 | Group 4 | Abs Diff | Classification |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 50 | `winner_correct_mean` | 0.3143 | 0.3184 | 0.0041 | Methodological diff (G4 excludes 8 empirical ties in `cv5` $n=50$) |
| 50 | `kendall_tau_mean` | +0.2717 | +0.2670 | 0.0047 | Methodological diff (tie-excluded subset) |
| 50 | `optimism_mean` | +0.1008 | +0.0994 | 0.0014 | Methodological diff (tie-excluded subset) |
| 50 | `power_ordinary_mean` | 0.0859 | 0.0860 | 0.0001 | Rounding / tie-excluded subset |
| 100 | `winner_correct_mean` | 0.3643 | 0.3648 | 0.0005 | Methodological diff (G4 excludes 3 ties in `cv5` $n=100$) |
| 200 | `winner_correct_mean` | 0.4686 | 0.4691 | 0.0005 | Methodological diff (G4 excludes 3 ties in `cv5` $n=200$) |
| 500 | `winner_correct_mean` | 0.5929 | 0.5929 | 0.0000 | Exact match |
| 1000 | `winner_correct_mean` | 0.6443 | 0.6443 | 0.0000 | Exact match |
| 2000 | `winner_correct_mean` | 0.6614 | 0.6614 | 0.0000 | Exact match |

### Task 2 — Planning Calculator (50 Overall Cells)
- **48 / 50** cells match to `< 1e-4`.
- **2 / 50** cells differ slightly at `n=100` in `[0, 0.01)` under Nadeau–Bengio:
  - `cv5` `[0, 0.01)` $n=100$: Group 2 = `0.0183` (17 cells), Group 4 = `0.0200` (18 cells), `|Δ| = 0.0017`.
  - `repcv5x10` `[0, 0.01)` $n=100$: Group 2 = `0.0256` (17 cells), Group 4 = `0.0300` (18 cells), `|Δ| = 0.0044`.
- **Smallest $n$ for 0.80 Power:** Identical across all 20 `(subset, protocol, test, gap_group)` configurations (`beyond 2000` for all `cv5` Nadeau–Bengio overall cells).

### Task 3 — Ordering Reliability & Logistic Regression
- **77 / 80** empirical reliability cells match to `< 1e-6`.
- **3 / 80** cells differ slightly at `n=100` in `[0, 0.01)` due to the 1 exact truth-tie cell (`split80`: `0.5024` vs `0.5011`; `cv5`: `0.5259` vs `0.5167`; `repcv5x10`: `0.5094` vs `0.5067`).
- **Logistic Coefficients:** Both groups fit $\text{logit}\,P(\text{correct}) = \beta_0 + \beta_1\text{gap} + \beta_2\ln(n) + \beta_3(\text{gap}\times\ln n)$ separately per protocol:
  - `split80`: $\beta_0 = -0.6663$ vs $-0.6623$, $\beta_1 = -26.4677$ vs $-26.5405$, $\beta_2 = 0.1126$ vs $0.1120$, $\beta_3 = 8.5671$ vs $8.5785$.
  - `cv5`: $\beta_0 = -0.6166$ vs $-0.6370$, $\beta_1 = -41.1047$ vs $-40.3599$, $\beta_2 = 0.1258$ vs $0.1291$, $\beta_3 = 13.9120$ vs $13.7772$.
  - `repcv5x10`: $\beta_0 = -0.3430$ vs $-0.3464$, $\beta_1 = -42.8447$ vs $-42.7899$, $\beta_2 = 0.0646$ vs $0.0651$, $\beta_3 = 15.1271$ vs $15.1199$.

### Task 4 — Literature Mapping (107 Papers)
- **Population & Eligibility:** Identical (`76` mapped, `31` indeterminate).
- **`observed_gap`:** `0` differences `> 1e-9` across all 107 papers.
- **Estimated Reliability:** `mean_abs_diff = 0.000152`, `max_abs_diff = 0.000958`.
- **Verdicts & 95% Wilson CIs:** **100% identical** at `0.70` (49/76), `0.80` (60/76), and `0.90` (67/76).
- **`kfold` Nadeau–Bengio Power:** **100% identical** to 4 decimal places (`max_abs_diff = 0.000044`).

---

## 3. Points for Discussion with Group 4 / Professor
1. **Empirical Tie Handling in Task 1:** Group 4 excluded 296 empirical ties (following their Week 3 Group 4 rule), whereas Group 2 used lexicographical tie-breaking (following Week 3 Group 2 rule). Both are valid; worth noting on the shared comparison slide.
2. **Exact Truth Tie at $n=100$:** Excluding 1 exact truth-tie cell (`true_gap == 0`) vs. keeping it has zero impact on any scientific conclusion.
