# CSIT332 Step 4 — Component C Deliverable Report
## Real-Data Planning Calculator, Ordering Reliability, and Literature Audit Mapping

- **Official Course Group:** Group 2 *(General Repository Identity: Group 5)*
- **Team Members:** Akshay, Jitendra, Shaun, Krishang
- **Datasets Evaluated:** 7 real datasets (`adult`, `bank_marketing`, `covertype`, `credit_default`, `diabetes130`, `kick`, `magic_gamma`) from Component B (`rk4500/CSIT332-Component-B` @ `e40f77c`)
- **Literature Corpus:** 107 audited papers (`audit_merged.csv`) from Component D (`Jaycubic/Component_D_Published_Papers` @ `4201693`)

---

## 1. Context

Applied studies routinely compare several classifiers on a few hundred samples and name the best one. This project measures how often such comparisons can be trusted. From real datasets we built a setting in which the true performance of every classifier is known, drew thousands of small simulated studies from it, and compared what each study would conclude with the truth. From this we derive how much data is needed to tell two classifiers apart, and we check published studies against that requirement. The work is divided into four components: A prepares the datasets, B runs the simulated studies, C computes the statistics and the calculator, and D audits the published literature.

---

## 2. Task 1 — The Four Quantities on Real Data (Truth-at-$n$)

### Table 1: Cross-Dataset Summary Under `cv5` (Mean and Range Across 7 Real Datasets)

| $n$ | Winner-Correct Mean (Min–Max) | Kendall's $\tau_b$ Mean (Min–Max) | Optimism Mean (Min–Max) | Ordinary Power Mean (Min–Max) | Nadeau–Bengio Power Mean (Min–Max) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 50 | 0.3143 (0.1900–0.4600) | +0.2717 (+0.0403–+0.5227) | +0.1008 (+0.0487–+0.1407) | 0.0859 (0.0413–0.1567) | 0.0311 (0.0153–0.0620) |
| 100 | 0.3643 (0.1800–0.5500) | +0.3788 (+0.1160–+0.6169) | +0.0675 (+0.0358–+0.1048) | 0.1232 (0.0607–0.2227) | 0.0466 (0.0173–0.0887) |
| 200 | 0.4686 (0.1500–0.7500) | +0.5267 (+0.1640–+0.8176) | +0.0410 (+0.0093–+0.0779) | 0.1810 (0.0667–0.3460) | 0.0723 (0.0267–0.1387) |
| 500 | 0.5929 (0.2200–0.7800) | +0.6825 (+0.3613–+0.8133) | +0.0202 (+0.0051–+0.0431) | 0.3227 (0.1120–0.5953) | 0.1680 (0.0387–0.3967) |
| 1000 | 0.6443 (0.2800–0.9200) | +0.7383 (+0.3907–+0.8587) | +0.0122 (-0.0013–+0.0231) | 0.4282 (0.1267–0.6420) | 0.2750 (0.0400–0.5613) |
| 2000 | 0.6614 (0.2700–0.9400) | +0.7874 (+0.5453–+0.9373) | +0.0078 (-0.0016–+0.0140) | 0.5307 (0.2187–0.7527) | 0.3842 (0.0893–0.6147) |

### Small-Sample Performance and Role of Prevalence

At $n=50$ under `cv5`, per-dataset winner-correct rates range from `diabetes130` (0.1900) to `adult` (0.4600). Low-prevalence datasets (`bank_marketing` 11.7%, `diabetes130` 11.2%, `kick` 12.3%) have only ~6 positive cases at $n=50$, which increases AUC variance and depresses `cv5` ranking stability and power. However, prevalence alone does not explain all small-sample difficulty: close true AUC gaps between top classifiers (e.g., tight `rf` vs `svm`/`gb` margins) also depress winner-correct rates.

---

## 3. Task 2 — The Planning Calculator (Pooled Across 7 Datasets)

### Planning Calculator — overall

| Protocol | Test | True Gap Group | n=50 | n=100 | n=200 | n=500 | n=1000 | n=2000 | Smallest $n$ for 0.80 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cv5` | `ordinary` | [0, 0.01) | 0.043 | 0.047 | 0.056 | 0.071 | 0.068 | 0.091 | **beyond 2000** |
| `cv5` | `ordinary` | [0.01, 0.02) | 0.044 | 0.064 | 0.072 | 0.095 | 0.123 | 0.188 | **beyond 2000** |
| `cv5` | `ordinary` | [0.02, 0.05) | 0.069 | 0.095 | 0.142 | 0.201 | 0.333 | 0.483 | **beyond 2000** |
| `cv5` | `ordinary` | [0.05, 0.10) | 0.105 | 0.171 | 0.254 | 0.527 | 0.754 | 0.893 | **n = 2000** |
| `cv5` | `ordinary` | 0.10 and above | 0.236 | 0.488 | 0.487 | 0.611 | 0.759 | 0.951 | **n = 2000** |
| `cv5` | `nadeau_bengio` | [0, 0.01) | 0.015 | 0.018 | 0.020 | 0.019 | 0.024 | 0.027 | **beyond 2000** |
| `cv5` | `nadeau_bengio` | [0.01, 0.02) | 0.016 | 0.018 | 0.025 | 0.038 | 0.038 | 0.069 | **beyond 2000** |
| `cv5` | `nadeau_bengio` | [0.02, 0.05) | 0.021 | 0.031 | 0.052 | 0.079 | 0.155 | 0.258 | **beyond 2000** |
| `cv5` | `nadeau_bengio` | [0.05, 0.10) | 0.042 | 0.067 | 0.104 | 0.299 | 0.563 | 0.780 | **beyond 2000** |
| `cv5` | `nadeau_bengio` | 0.10 and above | 0.095 | 0.227 | 0.217 | 0.357 | 0.493 | 0.789 | **beyond 2000** |
| `repcv5x10` | `ordinary` | [0, 0.01) | 0.278 | 0.283 | 0.329 | 0.384 | — | — | **beyond 500** |
| `repcv5x10` | `ordinary` | [0.01, 0.02) | 0.336 | 0.372 | 0.408 | 0.520 | — | — | **beyond 500** |
| `repcv5x10` | `ordinary` | [0.02, 0.05) | 0.400 | 0.502 | 0.603 | 0.686 | — | — | **beyond 500** |
| `repcv5x10` | `ordinary` | [0.05, 0.10) | 0.571 | 0.677 | 0.805 | 0.935 | — | — | **n = 200** |
| `repcv5x10` | `ordinary` | 0.10 and above | 0.780 | 0.985 | 0.966 | 0.971 | — | — | **n = 100** |
| `repcv5x10` | `nadeau_bengio` | [0, 0.01) | 0.009 | 0.026 | 0.029 | 0.045 | — | — | **beyond 500** |
| `repcv5x10` | `nadeau_bengio` | [0.01, 0.02) | 0.029 | 0.026 | 0.047 | 0.074 | — | — | **beyond 500** |
| `repcv5x10` | `nadeau_bengio` | [0.02, 0.05) | 0.036 | 0.069 | 0.125 | 0.213 | — | — | **beyond 500** |
| `repcv5x10` | `nadeau_bengio` | [0.05, 0.10) | 0.075 | 0.158 | 0.251 | 0.621 | — | — | **beyond 500** |
| `repcv5x10` | `nadeau_bengio` | 0.10 and above | 0.254 | 0.665 | 0.620 | 0.751 | — | — | **beyond 500** |

### Planning Calculator — low_prevalence (<20%)

| Protocol | Test | True Gap Group | n=50 | n=100 | n=200 | n=500 | n=1000 | n=2000 | Smallest $n$ for 0.80 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cv5` | `ordinary` | [0, 0.01) | 0.049 | 0.038 | 0.050 | 0.073 | 0.054 | 0.053 | **beyond 2000** |
| `cv5` | `ordinary` | [0.01, 0.02) | 0.033 | 0.055 | 0.065 | 0.070 | 0.080 | 0.102 | **beyond 2000** |
| `cv5` | `ordinary` | [0.02, 0.05) | 0.064 | 0.067 | 0.082 | 0.118 | 0.190 | 0.291 | **beyond 2000** |
| `cv5` | `ordinary` | [0.05, 0.10) | 0.102 | 0.095 | 0.154 | 0.258 | 0.420 | 0.649 | **beyond 2000** |
| `cv5` | `ordinary` | 0.10 and above | 0.140 | nan | 0.255 | 0.542 | 0.759 | 0.951 | **n = 2000** |
| `cv5` | `nadeau_bengio` | [0, 0.01) | 0.018 | 0.015 | 0.020 | 0.017 | 0.014 | 0.019 | **beyond 2000** |
| `cv5` | `nadeau_bengio` | [0.01, 0.02) | 0.012 | 0.013 | 0.026 | 0.033 | 0.031 | 0.048 | **beyond 2000** |
| `cv5` | `nadeau_bengio` | [0.02, 0.05) | 0.020 | 0.021 | 0.029 | 0.037 | 0.064 | 0.111 | **beyond 2000** |
| `cv5` | `nadeau_bengio` | [0.05, 0.10) | 0.034 | 0.034 | 0.064 | 0.116 | 0.194 | 0.355 | **beyond 2000** |
| `cv5` | `nadeau_bengio` | 0.10 and above | 0.040 | nan | 0.085 | 0.270 | 0.493 | 0.789 | **beyond 2000** |
| `repcv5x10` | `ordinary` | [0, 0.01) | 0.273 | 0.264 | 0.283 | 0.307 | — | — | **beyond 500** |
| `repcv5x10` | `ordinary` | [0.01, 0.02) | 0.329 | 0.353 | 0.384 | 0.425 | — | — | **beyond 500** |
| `repcv5x10` | `ordinary` | [0.02, 0.05) | 0.392 | 0.409 | 0.477 | 0.547 | — | — | **beyond 500** |
| `repcv5x10` | `ordinary` | [0.05, 0.10) | 0.513 | 0.515 | 0.700 | 0.837 | — | — | **n = 500** |
| `repcv5x10` | `ordinary` | 0.10 and above | 0.600 | nan | 0.880 | 0.960 | — | — | **n = 200** |
| `repcv5x10` | `nadeau_bengio` | [0, 0.01) | 0.011 | 0.025 | 0.023 | 0.040 | — | — | **beyond 500** |
| `repcv5x10` | `nadeau_bengio` | [0.01, 0.02) | 0.031 | 0.013 | 0.045 | 0.045 | — | — | **beyond 500** |
| `repcv5x10` | `nadeau_bengio` | [0.02, 0.05) | 0.044 | 0.048 | 0.063 | 0.111 | — | — | **beyond 500** |
| `repcv5x10` | `nadeau_bengio` | [0.05, 0.10) | 0.076 | 0.091 | 0.127 | 0.300 | — | — | **beyond 500** |
| `repcv5x10` | `nadeau_bengio` | 0.10 and above | 0.220 | nan | 0.230 | 0.692 | — | — | **beyond 500** |

### Planning Calculator — higher_prevalence (>=20%)

| Protocol | Test | True Gap Group | n=50 | n=100 | n=200 | n=500 | n=1000 | n=2000 | Smallest $n$ for 0.80 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cv5` | `ordinary` | [0, 0.01) | 0.030 | 0.060 | 0.064 | 0.070 | 0.076 | 0.113 | **beyond 2000** |
| `cv5` | `ordinary` | [0.01, 0.02) | 0.055 | 0.071 | 0.081 | 0.106 | 0.148 | 0.250 | **beyond 2000** |
| `cv5` | `ordinary` | [0.02, 0.05) | 0.072 | 0.116 | 0.177 | 0.325 | 0.519 | 0.676 | **beyond 2000** |
| `cv5` | `ordinary` | [0.05, 0.10) | 0.107 | 0.217 | 0.321 | 0.647 | 0.869 | 0.977 | **n = 1000** |
| `cv5` | `ordinary` | 0.10 and above | 0.247 | 0.488 | 0.580 | 0.785 | — | — | **beyond 2000** |
| `cv5` | `nadeau_bengio` | [0, 0.01) | 0.007 | 0.024 | 0.020 | 0.020 | 0.030 | 0.032 | **beyond 2000** |
| `cv5` | `nadeau_bengio` | [0.01, 0.02) | 0.020 | 0.023 | 0.022 | 0.040 | 0.043 | 0.084 | **beyond 2000** |
| `cv5` | `nadeau_bengio` | [0.02, 0.05) | 0.021 | 0.038 | 0.066 | 0.142 | 0.274 | 0.405 | **beyond 2000** |
| `cv5` | `nadeau_bengio` | [0.05, 0.10) | 0.047 | 0.086 | 0.131 | 0.381 | 0.691 | 0.928 | **n = 2000** |
| `cv5` | `nadeau_bengio` | 0.10 and above | 0.101 | 0.227 | 0.270 | 0.575 | — | — | **beyond 2000** |
| `repcv5x10` | `ordinary` | [0, 0.01) | 0.290 | 0.314 | 0.384 | 0.412 | — | — | **beyond 500** |
| `repcv5x10` | `ordinary` | [0.01, 0.02) | 0.345 | 0.389 | 0.443 | 0.562 | — | — | **beyond 500** |
| `repcv5x10` | `ordinary` | [0.02, 0.05) | 0.405 | 0.572 | 0.675 | 0.894 | — | — | **n = 500** |
| `repcv5x10` | `ordinary` | [0.05, 0.10) | 0.605 | 0.772 | 0.874 | 0.979 | — | — | **n = 200** |
| `repcv5x10` | `ordinary` | 0.10 and above | 0.800 | 0.985 | 1.000 | 1.000 | — | — | **n = 50** |
| `repcv5x10` | `nadeau_bengio` | [0, 0.01) | 0.005 | 0.026 | 0.036 | 0.048 | — | — | **beyond 500** |
| `repcv5x10` | `nadeau_bengio` | [0.01, 0.02) | 0.028 | 0.037 | 0.050 | 0.087 | — | — | **beyond 500** |
| `repcv5x10` | `nadeau_bengio` | [0.02, 0.05) | 0.031 | 0.084 | 0.160 | 0.366 | — | — | **beyond 500** |
| `repcv5x10` | `nadeau_bengio` | [0.05, 0.10) | 0.075 | 0.198 | 0.333 | 0.764 | — | — | **beyond 500** |
| `repcv5x10` | `nadeau_bengio` | 0.10 and above | 0.258 | 0.665 | 0.776 | 0.900 | — | — | **n = 500** |

![Task 2 Planning Calculator](plots/task2_planning_calculator.png)

---

## 4. Task 3 — Ordering Reliability & Logistic Regression Model

### Table 3A: Empirical Pooled Ordering Reliability Across 7 Datasets

| Protocol | True Gap Group | n=50 | n=100 | n=200 | n=500 | n=1000 | n=2000 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `split80` | [0, 0.01) | 0.46 | 0.50 | 0.50 | 0.57 | 0.56 | 0.58 |
| `split80` | [0.01, 0.02) | 0.48 | 0.50 | 0.53 | 0.61 | 0.64 | 0.68 |
| `split80` | [0.02, 0.05) | 0.52 | 0.59 | 0.65 | 0.68 | 0.76 | 0.84 |
| `split80` | [0.05, 0.10) | 0.59 | 0.66 | 0.74 | 0.86 | 0.93 | 0.97 |
| `split80` | 0.10 and above | 0.71 | 0.88 | 0.88 | 0.91 | 0.95 | 0.99 |
| `cv5` | [0, 0.01) | 0.51 | 0.53 | 0.53 | 0.57 | 0.63 | 0.65 |
| `cv5` | [0.01, 0.02) | 0.53 | 0.56 | 0.62 | 0.70 | 0.76 | 0.82 |
| `cv5` | [0.02, 0.05) | 0.61 | 0.68 | 0.75 | 0.81 | 0.89 | 0.94 |
| `cv5` | [0.05, 0.10) | 0.72 | 0.80 | 0.88 | 0.97 | 0.99 | 1.00 |
| `cv5` | 0.10 and above | 0.85 | 0.99 | 0.98 | 0.98 | 0.99 | 1.00 |
| `repcv5x10` | [0, 0.01) | 0.50 | 0.51 | 0.54 | 0.60 | — | — |
| `repcv5x10` | [0.01, 0.02) | 0.59 | 0.57 | 0.61 | 0.73 | — | — |
| `repcv5x10` | [0.02, 0.05) | 0.63 | 0.70 | 0.78 | 0.84 | — | — |
| `repcv5x10` | [0.05, 0.10) | 0.76 | 0.84 | 0.92 | 0.98 | — | — |
| `repcv5x10` | 0.10 and above | 0.88 | 0.99 | 0.99 | 0.99 | — | — |

### Table 3B: Fitted Logistic Regression Coefficients

Model: $\text{logit}\,P(\text{correct}) = \beta_0 + \beta_{\text{gap}}\cdot\text{gap} + \beta_{\ln n}\cdot\ln(n) + \beta_{\text{int}}\cdot(\text{gap}\times\ln n)$

| Protocol | Intercept ($\beta_0$) | $\beta_{\text{gap}}$ | $\beta_{\ln n}$ | $\beta_{\text{gap}\times\ln n}$ | Weighted Obs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `split80` | -0.6663 | -26.4677 | +0.1126 | +8.5671 | 62,900 |
| `cv5` | -0.6166 | -41.1047 | +0.1258 | +13.9120 | 62,900 |
| `repcv5x10` | -0.3430 | -42.8447 | +0.0646 | +15.1271 | 20,950 |

**Model-vs-Table Agreement:** Mean absolute difference between empirical pooled reliability and fitted logistic predictions across all protocol $\times$ gap $\times$ $n$ cells is **0.0172** (max: **0.0548**).

![Task 3 Ordering Reliability](plots/task3_ordering_reliability.png)

---

## 5. Task 4 — Published Literature Mapping (`audit_merged.csv`)

Of the **107** audited papers in `audit_merged.csv`, **76** are mappable onto the real-data ordering-reliability calculator and **31** are **indeterminate** (18 ineligible under inclusion criteria: 8 non-AUC + 10 missing `NR` values; 13 excluded by protocol: 8 `external` + 5 `other`).

### Headline Results: Share of Mapped Papers Judged Unreliable (95% Wilson CI)

| Reliability Threshold | Mapped Papers | Reliable | Unreliable | Unreliable Share (%) | 95% Wilson CI |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$\ge$ 0.70** | 76 | 27 | 49 | **64.5%** | [53.3%, 74.3%] |
| **$\ge$ 0.80** | 76 | 16 | 60 | **78.9%** | [68.5%, 86.6%] |
| **$\ge$ 0.90** | 76 | 9 | 67 | **88.2%** | [79.0%, 93.6%] |

### Why This Estimate Is a Lower Bound

Two features of the mapping rule favor the published papers: (1) the observed gap (`winner_score - runner_up_score`) is inflated by the winner's curse, meaning the true underlying gap is usually smaller and the true ordering reliability lower; and (2) the rule evaluates only the winner against the runner-up, whereas most papers compare more than two models, which further reduces the probability of selecting the true best model. Therefore, the proportion of papers judged unreliable is a conservative lower bound.

For the 2 mappable papers with negative observed gaps (`paper_id=66`: $-0.0100$, `paper_id=80`: $-0.0001$, where the abstract-declared winner scored below another model in the paper's table), `observed_gap` is preserved as negative in `outputs/mapping.csv` and clamped to `0.0` when evaluating the non-negative Task 3 model (both yield `< 0.50` reliability and `unreliable` at all thresholds).

### Nadeau–Bengio Power for `kfold` Papers (14 Mapped)

| Paper ID | Sample Size | Clamped $n$ | Observed Gap | Ordering Reliability | Nadeau–Bengio Power (`cv5`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 2 | 11884 | 2000 | +0.0310 | 0.912 | 0.258 |
| 17 | 8527 | 2000 | +0.0190 | 0.828 | 0.069 |
| 18 | 143043 | 2000 | +0.0060 | 0.674 | 0.027 |
| 21 | 3468 | 2000 | +0.0453 | 0.963 | 0.258 |
| 40 | 8277 | 2000 | +0.0230 | 0.861 | 0.258 |
| 56 | 354 | 354 | +0.1000 | 0.985 | 0.226 |
| 57 | 768 | 768 | +0.0269 | 0.832 | 0.126 |
| 58 | 4743 | 2000 | +0.0517 | 0.975 | 0.780 |
| 64 | 1190 | 1190 | +0.0300 | 0.880 | 0.181 |
| 65 | 5264 | 2000 | +0.0004 | 0.590 | 0.027 |
| 66 | 5371 | 2000 | -0.0100 | 0.584 | 0.027 |
| 67 | 2584 | 2000 | +0.0040 | 0.645 | 0.027 |
| 69 | 18388 | 2000 | +0.1790 | 1.000 | 0.789 |
| 103 | 236 | 236 | +0.0090 | 0.595 | 0.020 |

---

## 6. Limitations, Conclusion & Reproducibility

- **Limitations:** Preliminary results cover 7 real datasets and 107 open-access English papers; `holdout` papers map to `split80` (80/20 split) regardless of exact test fraction; 1 `nested_cv` paper is proxied via `cv5`.
- **Reproducibility:** Run `python "Week 4/generate_step4_deliverables.py"` and `python "Week 4/verify_step4.py"` from repository root using pinned dependencies in `Week 4/requirements.txt`.
