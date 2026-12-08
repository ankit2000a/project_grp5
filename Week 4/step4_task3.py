"""
CSIT332 Step 4 (Week 4) — Component C (Official Group 2 / Team Identity: Group 5)
Task 3: Ordering Reliability & Logistic Regression Smooth Model.

For every classifier pair, dataset, protocol (split80, cv5, repcv5x10), and sample size:
1. Computes replicate-level binary ordering outcome:
   1 if replicate_mean_auc(truly_better) > replicate_mean_auc(truly_worse) else 0.
2. Pools across the 7 real datasets and groups by true AUC gap bin.
3. Fits a separate logistic regression per protocol:
   logit(P(correct_order)) = beta_0 + beta_1 * true_gap + beta_2 * log(n) + beta_3 * (true_gap * log(n))
"""

import os
from itertools import combinations
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

from step4_task1 import REAL_DATASETS
from step4_task2 import GAP_BINS, assign_gap_bin
from component_c import CLASSIFIER_IDS, PROTOCOLS, load_datasets, get_truth_subset


def collect_replicate_ordering_outcomes(
    data_dir: str,
    datasets: List[str] = REAL_DATASETS,
) -> pd.DataFrame:
    """
    Collect replicate-level binary ordering outcomes across all 7 datasets,
    3 protocols, 15 pairs, and applicable sample sizes.
    """
    pairs = list(combinations(sorted(CLASSIFIER_IDS), 2))
    rows = []

    for d in datasets:
        print(f"  [Task 3] Collecting ordering outcomes for: {d}...")
        r_path = os.path.join(data_dir, d, f"results_{d}.csv")
        t_path = os.path.join(data_dir, d, f"truth_{d}.csv")
        results_df, truth_df, _ = load_datasets(results_path=r_path, truth_path=t_path, stability_path=None)

        # Pre-aggregate all replicate means in one vectorized groupby for speed
        rep_means = (
            results_df.groupby(["protocol_id", "n_sub", "replicate_id", "classifier_id"])["auc"]
            .mean()
            .unstack("classifier_id")
        )

        for proto in PROTOCOLS:
            if proto not in rep_means.index.get_level_values(0):
                continue
            proto_slice = rep_means.loc[proto]
            n_vals = sorted(proto_slice.index.get_level_values(0).unique().tolist())

            for n in n_vals:
                truth_sub = get_truth_subset(truth_df, dataset_id=d, n_sub=n, mode="per_sample")
                tr_map = dict(zip(truth_sub["classifier_id"], truth_sub["true_auc"]))
                n_slice = proto_slice.loc[n]

                for c1, c2 in pairs:
                    t1, t2 = float(tr_map[c1]), float(tr_map[c2])
                    if np.isclose(t1, t2, atol=1e-12):
                        continue  # Exact truth tie: no truly better classifier

                    better, worse = (c1, c2) if t1 > t2 else (c2, c1)
                    true_gap = abs(t1 - t2)

                    auc_better = n_slice[better].to_numpy(dtype=float)
                    auc_worse = n_slice[worse].to_numpy(dtype=float)
                    correct = (auc_better > auc_worse).astype(int)

                    rows.append({
                        "dataset_id": d,
                        "protocol_id": proto,
                        "n_sub": int(n),
                        "pair": f"{c1}_vs_{c2}",
                        "true_gap": true_gap,
                        "gap_group": assign_gap_bin(true_gap),
                        "num_replicates": len(correct),
                        "num_correct": int(correct.sum()),
                        "ordering_reliability": float(correct.mean()),
                    })

    return pd.DataFrame(rows)


def build_ordering_reliability_table(df_pair_rel: pd.DataFrame) -> pd.DataFrame:
    """
    Pool ordering reliability across datasets by protocol, gap group, and sample size.
    Weighted by replicate count (all pairs have equal replicate counts per protocol/n_sub).
    """
    rows = []
    for proto in PROTOCOLS:
        sub_p = df_pair_rel[df_pair_rel["protocol_id"] == proto]
        n_vals = [50, 100, 200, 500] if proto == "repcv5x10" else [50, 100, 200, 500, 1000, 2000]

        for gap_label, _, _ in GAP_BINS:
            sub_pg = sub_p[sub_p["gap_group"] == gap_label]
            row = {"protocol_id": proto, "gap_group": gap_label}
            for n in [50, 100, 200, 500, 1000, 2000]:
                if n not in n_vals:
                    row[f"n_{n}"] = np.nan
                    continue
                sub_pgn = sub_pg[sub_pg["n_sub"] == n]
                if sub_pgn.empty:
                    row[f"n_{n}"] = np.nan
                else:
                    total_reps = sub_pgn["num_replicates"].sum()
                    total_corr = sub_pgn["num_correct"].sum()
                    row[f"n_{n}"] = float(total_corr / total_reps)
            rows.append(row)

    return pd.DataFrame(rows)


def fit_ordering_reliability_models(
    df_pair_rel: pd.DataFrame,
) -> Tuple[Dict[str, Dict[str, float]], pd.DataFrame]:
    """
    Fit unregularized logistic regression separately for each protocol using
    weighted binomial counts (num_correct successes, num_replicates - num_correct failures):
      logit(P(correct)) = intercept + b_gap * true_gap + b_log_n * log(n) + b_inter * (true_gap * log(n))
    """
    models_dict: Dict[str, Dict[str, float]] = {}
    coef_rows = []

    for proto in PROTOCOLS:
        sub = df_pair_rel[df_pair_rel["protocol_id"] == proto].copy()
        gap = sub["true_gap"].to_numpy(dtype=float)
        log_n = np.log(sub["n_sub"].to_numpy(dtype=float))
        inter = gap * log_n
        X_base = np.column_stack([gap, log_n, inter])

        # Expand to weighted binary rows (successes + failures) for exact MLE
        X = np.vstack([X_base, X_base])
        y = np.concatenate([np.ones(len(sub), dtype=int), np.zeros(len(sub), dtype=int)])
        w = np.concatenate([
            sub["num_correct"].to_numpy(dtype=float),
            (sub["num_replicates"] - sub["num_correct"]).to_numpy(dtype=float),
        ])
        mask = w > 0
        clf = LogisticRegression(C=1e9, solver="lbfgs", max_iter=2000)
        clf.fit(X[mask], y[mask], sample_weight=w[mask])

        b0 = float(clf.intercept_[0])
        b_gap, b_log_n, b_inter = [float(c) for c in clf.coef_[0]]

        models_dict[proto] = {
            "intercept": b0,
            "beta_gap": b_gap,
            "beta_log_n": b_log_n,
            "beta_gap_x_log_n": b_inter,
        }
        coef_rows.append({
            "protocol_id": proto,
            "intercept": b0,
            "beta_gap": b_gap,
            "beta_log_n": b_log_n,
            "beta_gap_x_log_n": b_inter,
            "n_observations_weighted": int(w.sum()),
        })

    return models_dict, pd.DataFrame(coef_rows)


def predict_ordering_reliability(
    models_dict: Dict[str, Dict[str, float]],
    protocol_id: str,
    gap: float,
    n_sub: float,
) -> float:
    """Predict ordering reliability P(correct) from the fitted Task 3 logistic model."""
    m = models_dict[protocol_id]
    ln_n = float(np.log(n_sub))
    logit = m["intercept"] + m["beta_gap"] * gap + m["beta_log_n"] * ln_n + m["beta_gap_x_log_n"] * (gap * ln_n)
    return float(1.0 / (1.0 + np.exp(-logit)))


def check_model_vs_table_agreement(
    df_pair_rel: pd.DataFrame,
    emp_table: pd.DataFrame,
    models_dict: Dict[str, Dict[str, float]],
) -> pd.DataFrame:
    """Compare empirical pooled ordering reliability against mean fitted predictions per cell."""
    df = df_pair_rel.copy()
    df["pred_prob"] = [
        predict_ordering_reliability(models_dict, r["protocol_id"], r["true_gap"], r["n_sub"])
        for _, r in df.iterrows()
    ]

    rows = []
    for _, er in emp_table.iterrows():
        proto = er["protocol_id"]
        gg = er["gap_group"]
        n_vals = [50, 100, 200, 500] if proto == "repcv5x10" else [50, 100, 200, 500, 1000, 2000]
        for n in n_vals:
            emp_val = float(er[f"n_{n}"])
            sub = df[(df["protocol_id"] == proto) & (df["gap_group"] == gg) & (df["n_sub"] == n)]
            fit_val = float(np.average(sub["pred_prob"], weights=sub["num_replicates"]))
            rows.append({
                "protocol_id": proto,
                "gap_group": gg,
                "n_sub": n,
                "empirical_reliability": emp_val,
                "fitted_reliability": fit_val,
                "abs_diff": abs(emp_val - fit_val),
            })
    return pd.DataFrame(rows)


def plot_task3_ordering_reliability(
    emp_table: pd.DataFrame,
    models_dict: Dict[str, Dict[str, float]],
    save_path: str,
) -> None:
    """Plot empirical vs logistic-regression fitted ordering reliability across protocols."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    gap_midpoints = {
        "[0, 0.01)": 0.005,
        "[0.01, 0.02)": 0.015,
        "[0.02, 0.05)": 0.035,
        "[0.05, 0.10)": 0.075,
        "0.10 and above": 0.14,
    }
    colors = ["#7f8c8d", "#3498db", "#2ecc71", "#f39c12", "#e74c3c"]
    titles = {
        "split80": "Single 80/20 Split (split80)",
        "cv5": "5-Fold Cross-Validation (cv5)",
        "repcv5x10": "10x Repeated 5-Fold CV (repcv5x10)",
    }

    for ax, proto in zip(axes, PROTOCOLS):
        n_vals = [50, 100, 200, 500] if proto == "repcv5x10" else [50, 100, 200, 500, 1000, 2000]
        n_smooth = np.geomspace(n_vals[0], n_vals[-1], 80)
        sub_p = emp_table[emp_table["protocol_id"] == proto]

        for (gap_label, _, _), col in zip(GAP_BINS, colors):
            row = sub_p[sub_p["gap_group"] == gap_label]
            if row.empty:
                continue
            ys = [float(row[f"n_{n}"].iloc[0]) for n in n_vals]
            ax.plot(n_vals, ys, marker="o", linestyle="none", color=col, markersize=6)
            y_fit = [
                predict_ordering_reliability(models_dict, proto, gap_midpoints[gap_label], ns)
                for ns in n_smooth
            ]
            ax.plot(n_smooth, y_fit, linestyle="-", linewidth=2.0, color=col, label=gap_label)

        ax.axhline(0.80, color="black", linestyle="--", linewidth=1.2, alpha=0.8)
        ax.axhline(0.50, color="gray", linestyle=":", linewidth=1.0, alpha=0.7)
        ax.set_xscale("log")
        ax.set_xticks(n_vals)
        ax.set_xticklabels([str(n) for n in n_vals])
        ax.set_ylim(0.45, 1.02)
        ax.set_title(titles[proto], fontsize=11, fontweight="bold")
        ax.set_xlabel("Sample Size (n)")
        ax.grid(True, linestyle=":", alpha=0.5)

    axes[0].set_ylabel("Ordering Reliability P(better > worse)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=True, fontsize=9)
    fig.suptitle(
        "Step 4 Task 3: Empirical Ordering Reliability (Points) vs. Logistic Fit (Curves)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.93])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=220)
    plt.close(fig)
