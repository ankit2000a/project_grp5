"""
CSIT332 Step 4 (Week 4) — Component C (Official Group 2 / Team Identity: Group 5)
Master Pipeline: Executes Tasks 1, 2, 3, and 4 on the 7 Component B real datasets
and Component D's merged 107-paper literature register (audit_merged.csv).
All paths are relative to this script so it runs cleanly from a fresh clone.
"""

import os
import sys
import numpy as np
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from step4_task1 import REAL_DATASETS, LOW_PREVALENCE_DATASETS, run_task1_all_datasets
from step4_task2 import run_task2_planning_calculator, plot_task2_planning_calculator
from step4_task3 import (
    collect_replicate_ordering_outcomes,
    build_ordering_reliability_table,
    fit_ordering_reliability_models,
    check_model_vs_table_agreement,
    plot_task3_ordering_reliability,
)
from step4_task4 import map_published_papers


def generate_all_step4_deliverables(base_dir: str = CURRENT_DIR) -> None:
    comp_b_dir = os.path.join(base_dir, "data", "component_b")
    comp_d_path = os.path.join(base_dir, "data", "component_d", "audit_merged.csv")
    out_dir = os.path.join(base_dir, "outputs")
    plot_dir = os.path.join(base_dir, "plots")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    print("=" * 80)
    print("CSIT332 STEP 4 — COMPONENT C (OFFICIAL GROUP 2) DELIVERABLES PIPELINE")
    print("=" * 80)

    # =========================================================================
    # TASK 1: FOUR QUANTITIES ON REAL DATA (7 DATASETS)
    # =========================================================================
    print("\n[TASK 1] Evaluating 4 quantities across 7 real datasets (truth-at-n)...")
    df_t1_full, df_t1_cv5_summary, df_pairs = run_task1_all_datasets(comp_b_dir, REAL_DATASETS)
    df_t1_full.to_csv(os.path.join(out_dir, "task1_per_dataset_protocol_summary.csv"), index=False)
    df_t1_cv5_summary.to_csv(os.path.join(out_dir, "task1_cv5_cross_dataset_summary.csv"), index=False)
    df_pairs.to_csv(os.path.join(out_dir, "task2_pair_level_power_real_data.csv"), index=False)
    print(" -> Saved Task 1 summaries and pair-level power CSV.")

    # =========================================================================
    # TASK 2: PLANNING CALCULATOR (OVERALL + PREVALENCE SPLIT)
    # =========================================================================
    print("\n[TASK 2] Building Planning Calculator (overall & by prevalence)...")
    calc_df = run_task2_planning_calculator(df_pairs)
    calc_df.to_csv(os.path.join(out_dir, "task2_planning_calculator.csv"), index=False)
    t2_plot = os.path.join(plot_dir, "task2_planning_calculator.png")
    plot_task2_planning_calculator(calc_df, t2_plot)
    print(f" -> Saved task2_planning_calculator.csv and {t2_plot}")

    # =========================================================================
    # TASK 3: ORDERING RELIABILITY & LOGISTIC REGRESSION
    # =========================================================================
    print("\n[TASK 3] Computing ordering reliability & fitting logistic models...")
    df_ord_raw = collect_replicate_ordering_outcomes(comp_b_dir, REAL_DATASETS)
    df_ord_raw.to_csv(os.path.join(out_dir, "task3_ordering_reliability_by_pair.csv"), index=False)

    emp_rel_table = build_ordering_reliability_table(df_ord_raw)
    emp_rel_table.to_csv(os.path.join(out_dir, "task3_ordering_reliability_table.csv"), index=False)

    models_dict, coef_df = fit_ordering_reliability_models(df_ord_raw)
    coef_df.to_csv(os.path.join(out_dir, "task3_logistic_coefficients.csv"), index=False)

    agree_df = check_model_vs_table_agreement(df_ord_raw, emp_rel_table, models_dict)
    agree_df.to_csv(os.path.join(out_dir, "task3_model_vs_table_agreement.csv"), index=False)

    t3_plot = os.path.join(plot_dir, "task3_ordering_reliability.png")
    plot_task3_ordering_reliability(emp_rel_table, models_dict, t3_plot)
    print(f" -> Saved Task 3 tables, coefficients, and {t3_plot}")

    # =========================================================================
    # TASK 4: MAP PUBLISHED PAPERS (audit_merged.csv)
    # =========================================================================
    print("\n[TASK 4] Mapping 107 audited papers onto the Task 3 reliability model...")
    audit_df = pd.read_csv(comp_d_path)
    mapping_df, headline_df = map_published_papers(audit_df, models_dict, calc_df)
    mapping_df.to_csv(os.path.join(out_dir, "mapping.csv"), index=False)
    headline_df.to_csv(os.path.join(out_dir, "task4_headline_verdicts.csv"), index=False)
    print(" -> Saved outputs/mapping.csv and outputs/task4_headline_verdicts.csv")

    # =========================================================================
    # WRITTEN DELIVERABLE REPORT
    # =========================================================================
    report_path = os.path.join(base_dir, "Group_2_Component_C_Step_4_Report.md")
    write_step4_report(
        report_path, df_t1_full, df_t1_cv5_summary, calc_df, emp_rel_table, coef_df, agree_df, mapping_df, headline_df
    )
    print(f" -> Generated {report_path}")
    print("\nALL STEP 4 DELIVERABLES SUCCESSFULLY PRODUCED!")


def write_step4_report(
    report_path: str,
    df_t1_full: pd.DataFrame,
    df_t1_cv5: pd.DataFrame,
    calc_df: pd.DataFrame,
    emp_rel_table: pd.DataFrame,
    coef_df: pd.DataFrame,
    agree_df: pd.DataFrame,
    mapping_df: pd.DataFrame,
    headline_df: pd.DataFrame,
) -> None:
    cv5_n50 = df_t1_full[(df_t1_full["protocol_id"] == "cv5") & (df_t1_full["n_sub"] == 50)].sort_values("winner_correct")
    mappable = mapping_df[mapping_df["verdict"] != "indeterminate"]
    indet = mapping_df[mapping_df["verdict"] == "indeterminate"]
    kfold_mapped = mapping_df[(mapping_df["protocol"] == "kfold") & (mapping_df["verdict"] != "indeterminate")]

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# CSIT332 Step 4 — Component C Deliverable Report\n")
        f.write("## Real-Data Planning Calculator, Ordering Reliability, and Literature Audit Mapping\n\n")
        f.write("- **Official Course Group:** Group 2 *(General Repository Identity: Group 5)*\n")
        f.write("- **Team Members:** Akshay, Jitendra, Shaun, Krishang\n")
        f.write("- **Datasets Evaluated:** 7 real datasets (`adult`, `bank_marketing`, `covertype`, `credit_default`, `diabetes130`, `kick`, `magic_gamma`) from Component B (`rk4500/CSIT332-Component-B` @ `e40f77c`)\n")
        f.write("- **Literature Corpus:** 107 audited papers (`audit_merged.csv`) from Component D (`Jaycubic/Component_D_Published_Papers` @ `4201693`)\n\n")
        f.write("---\n\n")

        f.write("## 1. Context\n\n")
        f.write(
            "Applied studies routinely compare several classifiers on a few hundred samples and name the best one. "
            "This project measures how often such comparisons can be trusted. From real datasets we built a setting in which "
            "the true performance of every classifier is known, drew thousands of small simulated studies from it, and compared "
            "what each study would conclude with the truth. From this we derive how much data is needed to tell two classifiers apart, "
            "and we check published studies against that requirement. The work is divided into four components: A prepares the datasets, "
            "B runs the simulated studies, C computes the statistics and the calculator, and D audits the published literature.\n\n"
        )
        f.write("---\n\n")

        f.write("## 2. Task 1 — The Four Quantities on Real Data (Truth-at-$n$)\n\n")
        f.write("### Table 1: Cross-Dataset Summary Under `cv5` (Mean and Range Across 7 Real Datasets)\n\n")
        f.write("| $n$ | Winner-Correct Mean (Min–Max) | Kendall's $\\tau_b$ Mean (Min–Max) | Optimism Mean (Min–Max) | Ordinary Power Mean (Min–Max) | Nadeau–Bengio Power Mean (Min–Max) |\n")
        f.write("| :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for _, r in df_t1_cv5.iterrows():
            f.write(
                f"| {int(r['n_sub'])} | {r['winner_correct_mean']:.4f} ({r['winner_correct_min']:.4f}–{r['winner_correct_max']:.4f}) | "
                f"{r['kendall_tau_mean']:+.4f} ({r['kendall_tau_min']:+.4f}–{r['kendall_tau_max']:+.4f}) | "
                f"{r['optimism_mean']:+.4f} ({r['optimism_min']:+.4f}–{r['optimism_max']:+.4f}) | "
                f"{r['power_ordinary_mean']:.4f} ({r['power_ordinary_min']:.4f}–{r['power_ordinary_max']:.4f}) | "
                f"{r['power_nb_mean']:.4f} ({r['power_nb_min']:.4f}–{r['power_nb_max']:.4f}) |\n"
            )
        f.write("\n### Small-Sample Performance and Role of Prevalence\n\n")
        f.write("At $n=50$ under `cv5`, per-dataset winner-correct rates range from ")
        f.write(f"`{cv5_n50.iloc[0]['dataset_id']}` ({cv5_n50.iloc[0]['winner_correct']:.4f}) to `{cv5_n50.iloc[-1]['dataset_id']}` ({cv5_n50.iloc[-1]['winner_correct']:.4f}). ")
        f.write(
            "Low-prevalence datasets (`bank_marketing` 11.7%, `diabetes130` 11.2%, `kick` 12.3%) have only ~6 positive cases at $n=50$, "
            "which increases AUC variance and depresses `cv5` ranking stability and power. However, prevalence alone does not explain all small-sample difficulty: "
            "close true AUC gaps between top classifiers (e.g., tight `rf` vs `svm`/`gb` margins) also depress winner-correct rates.\n\n"
        )
        f.write("---\n\n")

        f.write("## 3. Task 2 — The Planning Calculator (Pooled Across 7 Datasets)\n\n")
        for subset_name in ["overall", "low_prevalence (<20%)", "higher_prevalence (>=20%)"]:
            f.write(f"### Planning Calculator — {subset_name}\n\n")
            sub = calc_df[calc_df["subset"] == subset_name]
            f.write("| Protocol | Test | True Gap Group | n=50 | n=100 | n=200 | n=500 | n=1000 | n=2000 | Smallest $n$ for 0.80 |\n")
            f.write("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
            for _, r in sub.iterrows():
                n1000 = f"{r['n_1000']:.3f}" if pd.notna(r["n_1000"]) else "—"
                n2000 = f"{r['n_2000']:.3f}" if pd.notna(r["n_2000"]) else "—"
                f.write(
                    f"| `{r['protocol_id']}` | `{r['test_type']}` | {r['gap_group']} | "
                    f"{r['n_50']:.3f} | {r['n_100']:.3f} | {r['n_200']:.3f} | {r['n_500']:.3f} | {n1000} | {n2000} | **{r['smallest_n_80']}** |\n"
                )
            f.write("\n")
        f.write("![Task 2 Planning Calculator](plots/task2_planning_calculator.png)\n\n")
        f.write("---\n\n")

        f.write("## 4. Task 3 — Ordering Reliability & Logistic Regression Model\n\n")
        f.write("### Table 3A: Empirical Pooled Ordering Reliability Across 7 Datasets\n\n")
        f.write("| Protocol | True Gap Group | n=50 | n=100 | n=200 | n=500 | n=1000 | n=2000 |\n")
        f.write("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for _, r in emp_rel_table.iterrows():
            n1000 = f"{r['n_1000']:.2f}" if pd.notna(r["n_1000"]) else "—"
            n2000 = f"{r['n_2000']:.2f}" if pd.notna(r["n_2000"]) else "—"
            f.write(
                f"| `{r['protocol_id']}` | {r['gap_group']} | {r['n_50']:.2f} | {r['n_100']:.2f} | {r['n_200']:.2f} | {r['n_500']:.2f} | {n1000} | {n2000} |\n"
            )
        f.write("\n### Table 3B: Fitted Logistic Regression Coefficients\n\n")
        f.write("Model: $\\text{logit}\\,P(\\text{correct}) = \\beta_0 + \\beta_{\\text{gap}}\\cdot\\text{gap} + \\beta_{\\ln n}\\cdot\\ln(n) + \\beta_{\\text{int}}\\cdot(\\text{gap}\\times\\ln n)$\n\n")
        f.write("| Protocol | Intercept ($\\beta_0$) | $\\beta_{\\text{gap}}$ | $\\beta_{\\ln n}$ | $\\beta_{\\text{gap}\\times\\ln n}$ | Weighted Obs |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: |\n")
        for _, r in coef_df.iterrows():
            f.write(
                f"| `{r['protocol_id']}` | {r['intercept']:+.4f} | {r['beta_gap']:+.4f} | {r['beta_log_n']:+.4f} | {r['beta_gap_x_log_n']:+.4f} | {int(r['n_observations_weighted']):,} |\n"
            )
        f.write(
            f"\n**Model-vs-Table Agreement:** Mean absolute difference between empirical pooled reliability and fitted logistic predictions across all protocol $\\times$ gap $\\times$ $n$ cells is **{agree_df['abs_diff'].mean():.4f}** (max: **{agree_df['abs_diff'].max():.4f}**).\n\n"
        )
        f.write("![Task 3 Ordering Reliability](plots/task3_ordering_reliability.png)\n\n")
        f.write("---\n\n")

        f.write("## 5. Task 4 — Published Literature Mapping (`audit_merged.csv`)\n\n")
        f.write(
            f"Of the **107** audited papers in `audit_merged.csv`, **{len(mappable)}** are mappable onto the real-data ordering-reliability calculator "
            f"and **{len(indet)}** are **indeterminate** (18 ineligible under inclusion criteria: 8 non-AUC + 10 missing `NR` values; "
            f"13 excluded by protocol: 8 `external` + 5 `other`).\n\n"
        )
        f.write("### Headline Results: Share of Mapped Papers Judged Unreliable (95% Wilson CI)\n\n")
        f.write("| Reliability Threshold | Mapped Papers | Reliable | Unreliable | Unreliable Share (%) | 95% Wilson CI |\n")
        f.write("| :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for _, r in headline_df.iterrows():
            f.write(
                f"| **$\\ge$ {r['threshold']:.2f}** | {int(r['mapped_count'])} | {int(r['reliable_count'])} | {int(r['unreliable_count'])} | "
                f"**{r['unreliable_pct']:.1f}%** | [{r['wilson_ci95_low_pct']:.1f}%, {r['wilson_ci95_high_pct']:.1f}%] |\n"
            )
        f.write("\n### Why This Estimate Is a Lower Bound\n\n")
        f.write(
            "Two features of the mapping rule favor the published papers: (1) the observed gap (`winner_score - runner_up_score`) is inflated by the winner's curse, "
            "meaning the true underlying gap is usually smaller and the true ordering reliability lower; and (2) the rule evaluates only the winner against the runner-up, "
            "whereas most papers compare more than two models, which further reduces the probability of selecting the true best model. "
            "Therefore, the proportion of papers judged unreliable is a conservative lower bound.\n\n"
        )
        f.write(
            "For the 2 mappable papers with negative observed gaps (`paper_id=66`: $-0.0100$, `paper_id=80`: $-0.0001$, where the abstract-declared winner scored below "
            "another model in the paper's table), `observed_gap` is preserved as negative in `outputs/mapping.csv` and clamped to `0.0` when evaluating the non-negative Task 3 model "
            "(both yield `< 0.50` reliability and `unreliable` at all thresholds).\n\n"
        )
        f.write(f"### Nadeau–Bengio Power for `kfold` Papers ({len(kfold_mapped)} Mapped)\n\n")
        f.write("| Paper ID | Sample Size | Clamped $n$ | Observed Gap | Ordering Reliability | Nadeau–Bengio Power (`cv5`) |\n")
        f.write("| :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for _, r in kfold_mapped.iterrows():
            f.write(
                f"| {int(r['paper_id'])} | {int(r['sample_size'])} | {int(r['clamped_n'])} | {r['observed_gap']:+.4f} | "
                f"{r['estimated_reliability']:.3f} | {r['nb_power_kfold']:.3f} |\n"
            )
        f.write("\n---\n\n")

        f.write("## 6. Limitations, Conclusion & Reproducibility\n\n")
        f.write("- **Limitations:** Preliminary results cover 7 real datasets and 107 open-access English papers; `holdout` papers map to `split80` (80/20 split) regardless of exact test fraction; 1 `nested_cv` paper is proxied via `cv5`.\n")
        f.write("- **Reproducibility:** Run `python \"Week 4/generate_step4_deliverables.py\"` and `python \"Week 4/verify_step4.py\"` from repository root using pinned dependencies in `Week 4/requirements.txt`.\n")


if __name__ == "__main__":
    generate_all_step4_deliverables()
