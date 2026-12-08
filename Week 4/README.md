# CSIT332 Step 4 (Week 4) — Component C: Real-Data Calculator & Literature Mapping
## Principles of Machine Learning · Semester Project

**Official Course Group:** Group 2 *(General Repository Identity: Group 5)*  
**Members:** Akshay, Jitendra, Shaun, Krishang  
**Environment:** Python 3.13 / Miniconda (`requirements.txt`)

---

### 1. Overview
This folder implements **Step 4 — Component C** on the 7 real datasets from Component B (`rk4500/CSIT332-Component-B` @ `e40f77c`) and the merged 107-paper literature register from Component D (`Jaycubic/Component_D_Published_Papers` @ `4201693`):

1. **Task 1 (`step4_task1.py`):** Evaluates winner-correct rate, Kendall's $\tau_b$, selection optimism, and pairwise power across all 7 real datasets using truth-at-$n$ throughout.
2. **Task 2 (`step4_task2.py`):** Builds the cross-dataset planning calculator across 5 true-gap bins (`[0, 0.01)`, `[0.01, 0.02)`, `[0.02, 0.05)`, `[0.05, 0.10)`, `>= 0.10`), overall and split by prevalence (`< 20%` vs `>= 20%`).
3. **Task 3 (`step4_task3.py`):** Computes empirical pairwise ordering reliability and fits per-protocol logistic regression models ($\text{true\_gap}$, $\ln n$, $\text{true\_gap} \times \ln n$).
4. **Task 4 (`step4_task4.py`):** Maps all 107 papers in `audit_merged.csv` onto the Task 3 ordering-reliability model and Task 2 Nadeau–Bengio power (for `kfold` papers), reporting verdicts and 95% Wilson CIs at thresholds `0.70`, `0.80`, and `0.90`.

---

### 2. Reproducing from a Fresh Clone

```bash
pip install -r "Week 4/requirements.txt"
python "Week 4/generate_step4_deliverables.py"
python "Week 4/verify_step4.py"
```
