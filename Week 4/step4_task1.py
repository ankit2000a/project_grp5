"""
CSIT332 Step 4 (Week 4) — Component C (Official Group 2 / Team Identity: Group 5)
Task 1: The Four Quantities on Real Data (7 Component B Datasets).

Computes winner-correct, Kendall's tau-b, selection optimism, and pairwise power
(Ordinary & Nadeau-Bengio) using truth-at-n throughout for each dataset, protocol,
and sample size, then summarizes across datasets (mean & range for cv5).
"""

import os
import sys
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
WEEK3_DIR = os.path.normpath(os.path.join(CURRENT_DIR, "..", "Week 3"))
if WEEK3_DIR not in sys.path:
    sys.path.insert(0, WEEK3_DIR)

from component_c import (
    CLASSIFIER_IDS,
    PROTOCOLS,
    SAMPLE_SIZES,
    load_datasets,
    get_truth_subset,
    validate_replicate,
    calculate_replicate_means,
    compute_winner_correct,
    compute_kendall_tau,
    compute_optimism,
    compute_paired_tests,
)

REAL_DATASETS = [
    "adult",
    "bank_marketing",
    "covertype",
    "credit_default",
    "diabetes130",
    "kick",
    "magic_gamma",
]

LOW_PREVALENCE_DATASETS = {"bank_marketing", "diabetes130", "kick"}


def compute_dataset_protocol_metrics(
    dataset_id: str,
    data_dir: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute Task 1 four quantities for one real dataset across all protocols and sample sizes:
    1. winner_correct
    2. kendall_tau
    3. optimism
    4. pairwise power (ordinary & nadeau_bengio, averaged across 15 pairs for cv5 and repcv5x10)
    Uses truth-at-n (per_sample) throughout.
    """
    r_path = os.path.join(data_dir, dataset_id, f"results_{dataset_id}.csv")
    t_path = os.path.join(data_dir, dataset_id, f"truth_{dataset_id}.csv")
    results_df, truth_df, _ = load_datasets(results_path=r_path, truth_path=t_path, stability_path=None)

    from itertools import combinations
    pairs = list(combinations(sorted(CLASSIFIER_IDS), 2))

    summary_rows = []
    pair_rows = []

    for protocol_id in PROTOCOLS:
        proto_df = results_df[results_df["protocol_id"] == protocol_id]
        n_list = sorted(proto_df["n_sub"].unique().tolist())

        for n in n_list:
            sub_n = proto_df[proto_df["n_sub"] == n]
            truth_sub = get_truth_subset(truth_df, dataset_id=dataset_id, n_sub=n, mode="per_sample")
            if truth_sub.empty:
                continue

            # Vectorized fast path for replicate means after integrity check
            # Verify no NaNs and exact expected fold counts per replicate
            expected_rows_per_clf = {"split80": 1, "cv5": 5, "repcv5x10": 50}[protocol_id]
            rep_ids = sorted(sub_n["replicate_id"].unique().tolist())

            wc_list, tau_list, opt_list = [], [], []
            dropped = 0

            # Group by replicate_id once for speed
            for r_id, rep_df in sub_n.groupby("replicate_id", sort=True):
                if len(rep_df) != 6 * expected_rows_per_clf or rep_df["auc"].isna().any():
                    is_ok, _ = validate_replicate(rep_df, truth_df, protocol_id=protocol_id, n_sub=n)
                    if not is_ok:
                        dropped += 1
                        continue

                rep_summary = calculate_replicate_means(rep_df)
                wc_res = compute_winner_correct(rep_summary, truth_sub)
                tau_res = compute_kendall_tau(rep_summary, truth_sub)
                opt_res = compute_optimism(rep_summary, truth_sub)

                wc_list.append(wc_res["is_correct"])
                tau_list.append(tau_res["tau"])
                opt_list.append(opt_res["optimism"])

            # Pairwise tests for cv5 and repcv5x10
            ord_powers_all, nb_powers_all = [], []
            if protocol_id in ["cv5", "repcv5x10"]:
                for c1, c2 in pairs:
                    c1_t = float(truth_sub[truth_sub["classifier_id"] == c1]["true_auc"].iloc[0])
                    c2_t = float(truth_sub[truth_sub["classifier_id"] == c2]["true_auc"].iloc[0])
                    true_gap = c1_t - c2_t

                    p_ord_list, se_ord_list = [], []
                    p_nb_list, se_nb_list = [], []

                    for r_id, rep_df in sub_n.groupby("replicate_id", sort=True):
                        res = compute_paired_tests(
                            rep_df, truth_sub, c1_id=c1, c2_id=c2, protocol_id=protocol_id
                        )
                        p_ord_list.append(res["ord_power"])
                        se_ord_list.append(res["ord_sign_error"])
                        p_nb_list.append(res["nb_power"])
                        se_nb_list.append(res["nb_sign_error"])

                    ord_pwr = float(np.mean(p_ord_list))
                    nb_pwr = float(np.mean(p_nb_list))
                    ord_powers_all.append(ord_pwr)
                    nb_powers_all.append(nb_pwr)

                    for t_type, pwr, se in [
                        ("ordinary", ord_pwr, float(np.mean(se_ord_list))),
                        ("nadeau_bengio", nb_pwr, float(np.mean(se_nb_list))),
                    ]:
                        pair_rows.append({
                            "dataset_id": dataset_id,
                            "is_low_prevalence": dataset_id in LOW_PREVALENCE_DATASETS,
                            "protocol_id": protocol_id,
                            "test_type": t_type,
                            "sample_size": int(n),
                            "pair": f"{c1}_vs_{c2}",
                            "c1": c1,
                            "c2": c2,
                            "true_gap": true_gap,
                            "abs_gap": abs(true_gap),
                            "power": pwr,
                            "sign_error": se,
                            "num_replicates": len(p_ord_list),
                        })

            summary_rows.append({
                "dataset_id": dataset_id,
                "is_low_prevalence": dataset_id in LOW_PREVALENCE_DATASETS,
                "protocol_id": protocol_id,
                "n_sub": int(n),
                "valid_replicates": len(wc_list),
                "dropped_replicates": dropped,
                "winner_correct": float(np.mean(wc_list)),
                "kendall_tau": float(np.mean(tau_list)),
                "optimism": float(np.mean(opt_list)),
                "power_ordinary_mean": float(np.mean(ord_powers_all)) if ord_powers_all else np.nan,
                "power_nb_mean": float(np.mean(nb_powers_all)) if nb_powers_all else np.nan,
            })

    return pd.DataFrame(summary_rows), pd.DataFrame(pair_rows)


def run_task1_all_datasets(
    data_dir: str,
    datasets: List[str] = REAL_DATASETS,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Execute Task 1 across all 7 real datasets and build the cross-dataset summary
    (mean and range at each sample size for cv5, plus all protocols).
    """
    all_summary = []
    all_pairs = []

    for d in datasets:
        print(f"  [Task 1 & 2] Processing dataset: {d}...")
        df_s, df_p = compute_dataset_protocol_metrics(d, data_dir)
        all_summary.append(df_s)
        all_pairs.append(df_p)

    df_full = pd.concat(all_summary, ignore_index=True)
    df_pairs = pd.concat(all_pairs, ignore_index=True)

    # Cross-dataset summary for cv5 (mean and min/max range at each n_sub)
    cv5_df = df_full[df_full["protocol_id"] == "cv5"]
    agg_rows = []
    for n, grp in cv5_df.groupby("n_sub", sort=True):
        agg_rows.append({
            "protocol_id": "cv5",
            "n_sub": int(n),
            "num_datasets": len(grp),
            "winner_correct_mean": float(grp["winner_correct"].mean()),
            "winner_correct_min": float(grp["winner_correct"].min()),
            "winner_correct_max": float(grp["winner_correct"].max()),
            "kendall_tau_mean": float(grp["kendall_tau"].mean()),
            "kendall_tau_min": float(grp["kendall_tau"].min()),
            "kendall_tau_max": float(grp["kendall_tau"].max()),
            "optimism_mean": float(grp["optimism"].mean()),
            "optimism_min": float(grp["optimism"].min()),
            "optimism_max": float(grp["optimism"].max()),
            "power_ordinary_mean": float(grp["power_ordinary_mean"].mean()),
            "power_ordinary_min": float(grp["power_ordinary_mean"].min()),
            "power_ordinary_max": float(grp["power_ordinary_mean"].max()),
            "power_nb_mean": float(grp["power_nb_mean"].mean()),
            "power_nb_min": float(grp["power_nb_mean"].min()),
            "power_nb_max": float(grp["power_nb_mean"].max()),
        })

    df_cv5_summary = pd.DataFrame(agg_rows)
    return df_full, df_cv5_summary, df_pairs
