# CSIT332 — Component C: Final Project Report
## Real-Data Planning Calculator, Ordering Reliability, and Literature Audit Mapping

- **Course:** CSIT332 · Principles of Machine Learning (Semester Project)
- **Official Course Group:** Group 2 *(General Repository Identity: Group 5)*
- **Team Members:** Akshay, Jitendra, Shaun, Krishang
- **Repository:** `https://github.com/ankit2000a/project_grp5`
- **Step 4 Analysis Commit:** `b7133a6d581c59815a562179c5e58d7439ccf3da`
- **Group 4 Comparison Commit:** `c0216e951432b5e28b216df5ae8dc2bca0672c3e`

---

## 1. Context and Research Objective

Applied studies routinely compare several classifiers on a few hundred samples and name the best one. This project measures how often such comparisons can be trusted. From real datasets we built a setting in which the true performance of every classifier is known, drew thousands of small simulated studies from it, and compared what each study would conclude with the truth. From this we derive how much data is needed to tell two classifiers apart, and we check published studies against that requirement. The work is divided into four components: A prepares the datasets, B runs the simulated studies, C computes the statistics and the calculator, and D audits the published literature.

As **Official Group 2 (Component C)**, our Step 4 objective is to transition the statistical layer from the synthetic pilot to **seven real tabular datasets** (`adult`, `bank_marketing`, `covertype`, `credit_default`, `diabetes130`, `kick`, `magic_gamma`), build the **real-data planning calculator**, model **pairwise ordering reliability**, and map **107 published papers** (`audit_merged.csv`) onto the calculator to quantify the reliability of published machine learning comparisons.

---

## 2. Methodology

All evaluations use **truth-at-$n$** (`per_sample` ground truth on the held-out 30% frozen test set) rather than asymptotic truth, isolating finite-sample estimation variance and selection bias:

- **Task 1 (Four Quantities on Real Data):** For each of the 7 datasets, 3 protocols (`split80`, `cv5`, `repcv5x10`), and 6 sample sizes ($n \in \{50, 100, 200, 500, 1000, 2000\}$; `repcv5x10` up to $n=500$), we compute **winner-correct rate**, **Kendall's $\tau_b$**, **selection optimism** ($\text{AUC}_{\text{obs}}(\text{winner}) - \text{AUC}_{\text{true}}(\text{winner})$), and **pairwise power** (`cv5` and `repcv5x10` only; `split80` has 1 fold and receives no paired test). Ties in empirical replicate AUC are broken lexicographically.
- **Task 2 (Planning Calculator):** All 15 classifier pairs across 7 datasets are pooled and binned by absolute true AUC gap: `[0, 0.01)`, `[0.01, 0.02)`, `[0.02, 0.05)`, `[0.05, 0.10)`, and `>= 0.10`. We compare the **ordinary paired $t$-test** against the **Nadeau–Bengio corrected test** ($t_{\text{NB}} = \bar{d} / \sqrt{(1/J + 1/4)\,\text{var}(d)}$, $\text{df} = J-1$, where $J=5$ for `cv5` and $J=50$ for `repcv5x10`), overall and split by prevalence (`< 20%` vs `>= 20%`).
- **Task 3 (Ordering Reliability):** For each `(dataset, protocol, n, pair)` with non-tied truth, we compute the fraction of replicates where $\text{AUC}_{\text{rep}}(\text{better}) > \text{AUC}_{\text{rep}}(\text{worse})$. We then fit a separate unregularized logistic regression per protocol:
  $$\text{logit}\,P(\text{correct}) = \beta_0 + \beta_{\text{gap}}\cdot\text{gap} + \beta_{\ln n}\cdot\ln(n) + \beta_{\text{int}}\cdot(\text{gap}\times\ln n)$$
- **Task 4 (Literature Mapping):** Every paper in `audit_merged.csv` (107 papers) is retained. Papers are eligible if `gap_metric == 'AUC'` and `sample_size`, `winner_score`, `runner_up_score` are numeric. Protocols map as `holdout` $\to$ `split80`, `kfold` $\to$ `cv5`, `repeated_kfold` $\to$ `repcv5x10`, `nested_cv` $\to$ `cv5`, while `external`, `bootstrap`, `loocv`, and `other` are `indeterminate`. Sample sizes are clamped to $[50, 2000]$ ($[50, 500]$ for `repcv5x10`) and flagged. Observed gaps (`winner_score - runner_up_score`) preserve negative values; for the non-negative Task 3 model, negative gaps are evaluated at `0.0` and flagged. Verdicts and 95% Wilson score CIs are reported at thresholds `0.70`, `0.80` (primary), and `0.90`.

---

## 3. Task 1 Results Across Seven Real Datasets

| $n$ | Winner-Correct Mean (Min–Max) | Kendall's $\tau_b$ Mean (Min–Max) | Optimism Mean (Min–Max) | Ordinary Power Mean (Min–Max) | Nadeau–Bengio Power Mean (Min–Max) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 50 | 0.3143 (0.1900–0.4600) | +0.2717 (+0.0403–+0.5227) | +0.1008 (+0.0487–+0.1407) | 0.0859 (0.0413–0.1567) | 0.0311 (0.0153–0.0620) |
| 100 | 0.3643 (0.1800–0.5500) | +0.3788 (+0.1160–+0.6169) | +0.0675 (+0.0358–+0.1048) | 0.1232 (0.0607–0.2227) | 0.0466 (0.0173–0.0887) |
| 200 | 0.4686 (0.1500–0.7500) | +0.5267 (+0.1640–+0.8176) | +0.0410 (+0.0093–+0.0779) | 0.1810 (0.0667–0.3460) | 0.0723 (0.0267–0.1387) |
| 500 | 0.5929 (0.2200–0.7800) | +0.6825 (+0.3613–+0.8133) | +0.0202 (+0.0051–+0.0431) | 0.3227 (0.1120–0.5953) | 0.1680 (0.0387–0.3967) |
| 1000 | 0.6443 (0.2800–0.9200) | +0.7383 (+0.3907–+0.8587) | +0.0122 (-0.0013–+0.0231) | 0.4282 (0.1267–0.6420) | 0.2750 (0.0400–0.5613) |
| 2000 | 0.6614 (0.2700–0.9400) | +0.7874 (+0.5453–+0.9373) | +0.0078 (-0.0016–+0.0140) | 0.5307 (0.2187–0.7527) | 0.3842 (0.0893–0.6147) |

At $n=50$ under `cv5`, `diabetes130` (prevalence 11.2%) performs worst (`winner_correct = 0.1900`, $\tau_b = +0.0403$), while `adult` (23.9%) performs best (`0.4600`, $\tau_b = +0.5227$). Low-prevalence datasets (`bank_marketing` 11.7%, `diabetes130` 11.2%, `kick` 12.3%) have only ~6 positive cases at $n=50$, inflating AUC variance. However, prevalence alone does not explain all difficulty: tight true AUC gaps between top models (`rf` vs `svm`/`gb`) also depress winner-correctness.

---

## 4. Task 2: Real-Data Planning Calculator

Under the conservative **Nadeau–Bengio** test (`cv5`, overall), average power **never reaches 0.80 by $n=2000$** in any of the five gap bins (`0.027` for `[0, 0.01)`, `0.069` for `[0.01, 0.02)`, `0.258` for `[0.02, 0.05)`, `0.780` for `[0.05, 0.10)`, `0.789` for `>= 0.10`). Under `cv5` Ordinary, `0.80` is reached at **$n = 2000$** for `[0.05, 0.10)` (`0.893`) and `>= 0.10` (`0.951`). Splitting by prevalence shows that low-prevalence datasets (`< 20%`) require substantially larger samples: for `[0.05, 0.10)` under `cv5` Nadeau–Bengio at $n=2000$, low-prevalence power is **`0.355`** vs. **`0.928`** for higher-prevalence datasets (`>= 20%`).

![Task 2 Planning Calculator](plots/task2_planning_calculator.png)

---

## 5. Task 3: Ordering Reliability and Logistic Model

For the reference gap bin **`[0.02, 0.05)`**, our pooled empirical ordering reliability matches the professor's orientation table across all 16 cells:
- `split80`: `0.52, 0.59, 0.65, 0.68, 0.76, 0.84` ($n = 50 \dots 2000$)
- `cv5`: `0.61, 0.68, 0.75, 0.81, 0.89, 0.94` ($n = 50 \dots 2000$)
- `repcv5x10`: `0.63, 0.70, 0.78, 0.84` ($n = 50 \dots 500$)

The per-protocol logistic regressions achieve a mean absolute error of **`0.0172`** against the empirical table:
- `split80`: $\beta_0 = -0.6663,\; \beta_{\text{gap}} = -26.4677,\; \beta_{\ln n} = +0.1126,\; \beta_{\text{int}} = +8.5671$
- `cv5`: $\beta_0 = -0.6166,\; \beta_{\text{gap}} = -41.1047,\; \beta_{\ln n} = +0.1258,\; \beta_{\text{int}} = +13.9120$
- `repcv5x10`: $\beta_0 = -0.3430,\; \beta_{\text{gap}} = -42.8447,\; \beta_{\ln n} = +0.0646,\; \beta_{\text{int}} = +15.1271$

![Task 3 Ordering Reliability](plots/task3_ordering_reliability.png)

---

## 6. Task 4: Literature Mapping (`audit_merged.csv`)

Of **107** audited papers, **76** are mapped (`61` `holdout` $\to$ `split80`, `14` `kfold` $\to$ `cv5`, `1` `nested_cv` $\to$ `cv5`) and **31** are `indeterminate` (**18** ineligible: 8 non-AUC + 10 `NR`; **13** indeterminate protocols: 8 `external` + 5 `other`).

| Reliability Threshold | Mapped | Reliable | Unreliable | Unreliable Share (%) | 95% Wilson CI |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$\ge 0.70$** | 76 | 27 | 49 | **64.5%** | [53.3%, 74.3%] |
| **$\ge 0.80$ (Main)** | 76 | 16 | 60 | **78.9%** | [68.5%, 86.6%] |
| **$\ge 0.90$** | 76 | 9 | 67 | **88.2%** | [79.0%, 93.6%] |

**Lower-Bound Interpretation:** This `78.9%` unreliable rate is a conservative lower bound because (1) `observed_gap` is inflated by the winner's curse, and (2) the mapping evaluates only the winner vs. runner-up whereas most papers compare more than two models. For the 14 mapped `kfold` papers, Nadeau–Bengio power ranges from `0.020` to `0.789` (none reach `0.80`).

---

## 7. Independent Comparison with Official Group 4

Comparing our results against Official Group 4 (`palakrajput16/component-c`, commit `c0216e9`) confirms **100% agreement** on all raw inputs, the Task 3 orientation table, `kfold` Nadeau–Bengio power (`max_abs_diff = 0.000044`), and **all 76 per-paper verdicts** (`60/76 = 78.9%` unreliable at `0.80`). Minor numerical differences arise solely from two documented rules: (1) Group 4 excluded 296 empirical-winner ties in Task 1 (per their Week 3 rule) whereas Group 2 used lexicographical tie-breaking; and (2) Group 2 excluded 1 exact truth-tie cell at $n=100$ in Tasks 2–3 (`62,900` vs `63,000` observations), shifting Task 4 paper reliabilities by only `0.000152` on average with **zero verdict changes**.

---

## 8. Limitations, Conclusion, and Reproducibility

- **Limitations:** Results are preliminary (7 real datasets, 107 open-access English papers); `holdout` maps to `split80` regardless of exact split fraction; 44 papers with $n > 2000$ are clamped to $n=2000$.
- **Conclusion:** Across 7 real datasets, small-sample classifier comparisons (`n <= 200`) frequently misrank models, and **78.9% (60/76, 95% CI: 68.5%–86.6%)** of mappable published studies fall below 80% ordering reliability.
- **Reproducibility:** Clone `https://github.com/ankit2000a/project_grp5` (Step 4 commit `b7133a6d581c59815a562179c5e58d7439ccf3da`), install `Week 4/requirements.txt` (Python `3.13.5`, `numpy==2.3.5`, `pandas==2.3.3`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `matplotlib==3.10.7`), and run:
  ```bash
  python "Week 4/generate_step4_deliverables.py"
  python "Week 4/verify_step4.py"
  ```
