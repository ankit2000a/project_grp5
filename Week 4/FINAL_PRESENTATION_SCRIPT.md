# CSIT332 Step 4 — Component C Presentation Script (8–10 Minutes)
**Official Course Group 2** *(General Team Identity: Group 5)*  
**Speakers:** Akshay, Jitendra, Shaun, Krishang (Target: ~2.25 minutes per speaker, ~9 minutes total)

---

### Slide 1–2: Research Problem, Pipeline Role & Methodology — **Akshay (~2:15)**
- **Slide 1 (Title & Context):**
  "Good morning. We are Official Group 2, presenting Component C: the statistical layer and literature mapping. Applied ML papers routinely compare several classifiers on a few hundred samples and declare a winner. Our job in the four-component pipeline is to take Component B's simulated studies on real datasets, build a sample-size planning calculator, and map Component D's 107 published papers onto it."
- **Slide 2 (Methodology & Experimental Design):**
  "We evaluate seven real datasets from Component B—`adult`, `bank_marketing`, `covertype`, `credit_default`, `diabetes130`, `kick`, and `magic_gamma`—using truth-at-$n$ on the held-out 30% test set throughout, avoiding the asymptotic-truth bias we identified in Week 2. We compare three protocols (`split80`, `cv5`, `repcv5x10`) and two paired tests: the ordinary paired $t$-test and the Nadeau–Bengio corrected test, which accounts for 75% training-set overlap across 5-fold CV."

---

### Slide 3–4: Task 1 Findings & Task 2 Planning Calculator — **Jitendra (~2:15)**
- **Slide 3 (Task 1 — Real-Data Performance):**
  "On `cv5` across the seven datasets, small samples struggle: at $n=50$, average winner-correct rate is only `0.3143` (ranging from `0.1900` on `diabetes130` to `0.4600` on `adult`), with severe selection optimism of `+0.1008`. Low-prevalence datasets (`bank_marketing`, `diabetes130`, `kick`, all below 20%) have only about 6 positive cases at $n=50$, inflating variance—though tight true AUC gaps between `rf`, `svm`, and `gb` also drive errors."
- **Slide 4 (Task 2 — The Planning Calculator):**
  "Pooling all 15 pairs across the seven datasets into five true-gap bins shows how much data is needed for 80% power. Under the conservative Nadeau–Bengio test on `cv5`, average power **never reaches 0.80 by $n=2000$** in any gap bin (peaking at `0.780` for gaps of `0.05–0.10`). Splitting by prevalence reveals a stark gap: at $n=2000$ for `0.05–0.10`, higher-prevalence datasets reach `0.928` power while low-prevalence datasets reach only `0.355`."

---

### Slide 5–6: Task 3 Ordering Reliability & Task 4 Literature Mapping — **Shaun (~2:30)**
- **Slide 5 (Task 3 — Ordering Reliability):**
  "Since two-thirds of published papers use a single holdout split without a significance test, we measure **ordering reliability**: how often a study ranks the truly better model first. For gaps of `0.02–0.05`, `split80` at $n=200$ gets the order right only `65%` of the time, vs. `75%` for `cv5` and `78%` for `repcv5x10`. Our per-protocol logistic regressions (`true_gap`, $\ln n$, and their interaction) match the empirical table with a mean absolute difference of just `0.0172`."
- **Slide 6 (Task 4 — Literature Mapping):**
  "Mapping Component D's 107 papers onto our fitted Task 3 model: 76 papers are mappable and 31 are indeterminate (18 ineligible due to non-AUC metrics or `NR` values, plus 13 with `external`/`other` protocols). At our primary `0.80` threshold, **60 of 76 papers (78.9%, 95% Wilson CI: 68.5%–86.6%) are judged unreliable**. Even at `0.70`, `64.5%` are unreliable, and at `0.90`, `88.2%` are unreliable. None of the 14 mapped `kfold` papers reach 80% Nadeau–Bengio power."

---

### Slide 7–8: Group 2 vs. Group 4 Comparison, Limitations & Conclusion — **Krishang (~2:15)**
- **Slide 7 (Independent Comparison with Group 4):**
  "We independently compared our results against Official Group 4 (`c0216e9`). Both groups used identical raw inputs and reached the **exact same headline**: `60/76 (78.9%)` unreliable, with **zero** per-paper verdict differences and `0.000044` max difference on `kfold` Nadeau–Bengio power. The only differences—minor Task 1 shifts at $n \le 200$ (`0.3143` vs `0.3184`) and 1 exact truth-tie cell at $n=100$—stem from Week 3 tie-handling rules and do not affect any conclusion."
- **Slide 8 (Limitations & Conclusion):**
  "Our `78.9%` unreliable estimate is a **lower bound**: observed gaps are inflated by the winner's curse, and we only model winner vs. runner-up rather than all compared models. In conclusion, small-sample ML comparisons are frequently unreliable, and researchers need either much larger sample sizes or conservative paired testing. Thank you."
