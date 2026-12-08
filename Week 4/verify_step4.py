"""
CSIT332 Step 4 (Week 4) — Component C (Official Group 2 / Team Identity: Group 5)
Automated Verification & Independent Validation Test Suite.
"""

import os
import sys
import numpy as np
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from step4_task2 import assign_gap_bin
from step4_task3 import predict_ordering_reliability
from step4_task4 import wilson_ci, map_published_papers


def run_all_tests() -> None:
    out_dir = os.path.join(CURRENT_DIR, "outputs")
    passed = 0
    total = 0

    def check(name: str, cond: bool, detail: str) -> None:
        nonlocal passed, total
        total += 1
        tag = "PASS" if cond else "FAIL"
        if cond:
            passed += 1
        print(f"[TEST {total:02d}] [{tag}] {name}\n           {detail}")
        if not cond:
            raise AssertionError(f"Failed: {name} -> {detail}")

    # 1. Task 1 outputs exist & cover all 7 datasets
    t1_full = pd.read_csv(os.path.join(out_dir, "task1_per_dataset_protocol_summary.csv"))
    t1_cv5 = pd.read_csv(os.path.join(out_dir, "task1_cv5_cross_dataset_summary.csv"))
    check(
        "Task 1 7-Dataset Coverage",
        t1_full["dataset_id"].nunique() == 7 and len(t1_cv5) == 6 and (t1_full["dropped_replicates"] == 0).all(),
        f"Datasets={t1_full['dataset_id'].nunique()}, cv5 sample sizes={len(t1_cv5)}, dropped=0.",
    )

    # 2. Task 2 exact pair-level row count across 7 datasets: 7 * (180 + 120) = 2100
    df_pairs = pd.read_csv(os.path.join(out_dir, "task2_pair_level_power_real_data.csv"))
    check(
        "Task 2 Exact Pairwise Condition Count (2,100)",
        len(df_pairs) == 2100,
        f"Observed {len(df_pairs)} rows (7 datasets * 300 conditions = 2100).",
    )

    # 3. Task 2 planning calculator subsets (overall, low, high)
    calc_df = pd.read_csv(os.path.join(out_dir, "task2_planning_calculator.csv"))
    check(
        "Task 2 Planning Calculator Structure",
        set(calc_df["subset"].unique()) == {"overall", "low_prevalence (<20%)", "higher_prevalence (>=20%)"}
        and len(calc_df) == 60,
        f"Subsets={sorted(calc_df['subset'].unique())}, total rows={len(calc_df)}.",
    )

    # 4. Task 3 orientation table check (Gap [0.02, 0.05) vs csit332_step4_instructions.docx)
    emp_rel = pd.read_csv(os.path.join(out_dir, "task3_ordering_reliability_table.csv"))
    g02 = emp_rel[emp_rel["gap_group"] == "[0.02, 0.05)"].set_index("protocol_id")
    s80_50 = float(g02.loc["split80", "n_50"])
    cv5_500 = float(g02.loc["cv5", "n_500"])
    rep_200 = float(g02.loc["repcv5x10", "n_200"])
    check(
        "Task 3 Orientation Table Alignment",
        abs(s80_50 - 0.52) < 0.03 and abs(cv5_500 - 0.81) < 0.03 and abs(rep_200 - 0.78) < 0.03,
        f"split80@50={s80_50:.3f} (~0.52), cv5@500={cv5_500:.3f} (~0.81), repcv@200={rep_200:.3f} (~0.78).",
    )

    # 5. Task 3 logistic model agreement
    agree_df = pd.read_csv(os.path.join(out_dir, "task3_model_vs_table_agreement.csv"))
    check(
        "Task 3 Logistic Model vs Empirical Table Agreement",
        agree_df["abs_diff"].mean() < 0.03,
        f"Mean |emp - fit| = {agree_df['abs_diff'].mean():.4f} (< 0.03).",
    )

    # 6. Task 4 mapping.csv completeness (all 107 papers retained)
    mapping_df = pd.read_csv(os.path.join(out_dir, "mapping.csv"))
    indet_df = mapping_df[mapping_df["verdict"] == "indeterminate"]
    mapped_df = mapping_df[mapping_df["verdict"] != "indeterminate"]
    check(
        "Task 4 All 107 Papers Retained (76 Mapped + 31 Indeterminate)",
        len(mapping_df) == 107 and len(mapped_df) == 76 and len(indet_df) == 31,
        f"Total={len(mapping_df)}, Mapped={len(mapped_df)}, Indeterminate={len(indet_df)}.",
    )

    # 7. Negative observed_gap preservation check
    neg_rows = mapping_df[mapping_df["observed_gap"] < 0]
    check(
        "Task 4 Negative Observed Gaps Preserved",
        len(neg_rows) == 3 and set(neg_rows["paper_id"].tolist()) == {66, 80, 91},
        f"Negative gap paper_ids={neg_rows['paper_id'].tolist()}, gaps={neg_rows['observed_gap'].tolist()}.",
    )

    # 8. Protocol mapping exactness
    proto_pairs = set(zip(mapped_df["protocol"], mapped_df["mapped_protocol"]))
    expected_pairs = {("holdout", "split80"), ("kfold", "cv5"), ("nested_cv", "cv5")}
    check(
        "Task 4 Exact Protocol Mapping",
        proto_pairs == expected_pairs,
        f"Observed protocol mappings: {sorted(proto_pairs)}.",
    )

    # 9. Clamping check (low n < 50 and high n > 2000)
    low_clamp = mapped_df[mapped_df["sample_size"] < 50]
    high_clamp = mapped_df[mapped_df["sample_size"] > 2000]
    check(
        "Task 4 Sample-Size Clamping & Flagging",
        (low_clamp["clamped_n"] == 50).all()
        and (high_clamp["clamped_n"] == 2000).all()
        and low_clamp["flags"].str.contains("clamped_low_n").all()
        and high_clamp["flags"].str.contains("clamped_high_n").all(),
        f"Low clamped={len(low_clamp)}, High clamped={len(high_clamp)}.",
    )

    # 10. Thresholds 0.70, 0.80, 0.90 monotonicity & Wilson CI check
    hd = pd.read_csv(os.path.join(out_dir, "task4_headline_verdicts.csv")).set_index("threshold")
    u70, u80, u90 = int(hd.loc[0.70, "unreliable_count"]), int(hd.loc[0.80, "unreliable_count"]), int(hd.loc[0.90, "unreliable_count"])
    lo80, hi80 = wilson_ci(u80, 76)
    check(
        "Task 4 Verdict Monotonicity & Wilson 95% CI",
        u70 <= u80 <= u90
        and abs(hd.loc[0.80, "wilson_ci95_low_pct"] - 100.0 * lo80) < 1e-6
        and abs(hd.loc[0.80, "wilson_ci95_high_pct"] - 100.0 * hi80) < 1e-6,
        f"Unreliable counts: @0.70={u70}, @0.80={u80} ({100*u80/76:.1f}%), @0.90={u90}.",
    )

    print("=" * 80)
    print(f"STEP 4 VERIFICATION SUMMARY: {passed}/{total} TESTS PASSED (100%)")
    print("=" * 80)


if __name__ == "__main__":
    run_all_tests()
