"""
CSIT332 Step 4 (Week 4) — Component C (Official Group 2 / Team Identity: Group 5)
Task 2: The Planning Calculator Across Real Data.

Pools all 15 classifier pairs across the 7 real datasets, groups by true AUC gap:
  [0, 0.01), [0.01, 0.02), [0.02, 0.05), [0.05, 0.10), >= 0.10
Reports average power at each sample size and smallest n reaching 0.80 (or "beyond 2000" / "beyond 500")
for both Ordinary and Nadeau-Bengio tests under cv5 and repcv5x10.
Repeats separately for low-prevalence datasets (bank_marketing, diabetes130, kick; < 20%)
vs higher-prevalence datasets (adult, covertype, credit_default, magic_gamma; >= 20%).
"""

import os
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

GAP_BINS = [
    ("[0, 0.01)", 0.0, 0.01),
    ("[0.01, 0.02)", 0.01, 0.02),
    ("[0.02, 0.05)", 0.02, 0.05),
    ("[0.05, 0.10)", 0.05, 0.10),
    ("0.10 and above", 0.10, float("inf")),
]


def assign_gap_bin(abs_gap: float) -> str:
    """Assign an absolute true AUC gap to its Step 4 planning calculator bin."""
    for label, lo, hi in GAP_BINS:
        if lo <= abs_gap < hi:
            return label
    return "0.10 and above"


def build_planning_calculator(
    df_pairs: pd.DataFrame,
    subset_label: str = "overall",
    power_threshold: float = 0.80,
) -> pd.DataFrame:
    """
    Build the Task 2 planning calculator table from pooled pair-level test results.
    """
    df = df_pairs.copy()
    df["gap_group"] = df["abs_gap"].apply(assign_gap_bin)

    configs = [
        ("cv5", "ordinary", [50, 100, 200, 500, 1000, 2000], "beyond 2000"),
        ("cv5", "nadeau_bengio", [50, 100, 200, 500, 1000, 2000], "beyond 2000"),
        ("repcv5x10", "ordinary", [50, 100, 200, 500], "beyond 500"),
        ("repcv5x10", "nadeau_bengio", [50, 100, 200, 500], "beyond 500"),
    ]

    rows = []
    for protocol_id, test_type, sample_sizes, beyond_label in configs:
        sub_pt = df[(df["protocol_id"] == protocol_id) & (df["test_type"] == test_type)]

        for gap_label, _, _ in GAP_BINS:
            sub_g = sub_pt[sub_pt["gap_group"] == gap_label]
            powers_by_n = {}
            counts_by_n = {}
            min_n = None

            for n in sample_sizes:
                sub_gn = sub_g[sub_g["sample_size"] == n]
                counts_by_n[n] = len(sub_gn)
                if len(sub_gn) > 0:
                    p_mean = float(sub_gn["power"].mean())
                    powers_by_n[n] = p_mean
                    if p_mean >= power_threshold and min_n is None:
                        min_n = n
                else:
                    powers_by_n[n] = np.nan

            rows.append({
                "subset": subset_label,
                "protocol_id": protocol_id,
                "test_type": test_type,
                "gap_group": gap_label,
                "n_50": powers_by_n.get(50, np.nan),
                "n_100": powers_by_n.get(100, np.nan),
                "n_200": powers_by_n.get(200, np.nan),
                "n_500": powers_by_n.get(500, np.nan),
                "n_1000": powers_by_n.get(1000, np.nan),
                "n_2000": powers_by_n.get(2000, np.nan),
                "count_n50": counts_by_n.get(50, 0),
                "count_n500": counts_by_n.get(500, 0),
                "smallest_n_80": f"n = {min_n}" if min_n is not None else beyond_label,
            })

    return pd.DataFrame(rows)


def run_task2_planning_calculator(df_pairs: pd.DataFrame) -> pd.DataFrame:
    """
    Produce overall, low-prevalence (<20%), and higher-prevalence (>=20%)
    planning calculator tables.
    """
    t_overall = build_planning_calculator(df_pairs, subset_label="overall")
    t_low = build_planning_calculator(
        df_pairs[df_pairs["is_low_prevalence"] == True], subset_label="low_prevalence (<20%)"
    )
    t_high = build_planning_calculator(
        df_pairs[df_pairs["is_low_prevalence"] == False], subset_label="higher_prevalence (>=20%)"
    )
    return pd.concat([t_overall, t_low, t_high], ignore_index=True)


def plot_task2_planning_calculator(calc_df: pd.DataFrame, save_path: str) -> None:
    """Plot average empirical power across sample sizes by gap group (overall)."""
    overall = calc_df[calc_df["subset"] == "overall"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
    panels = [
        ("cv5", "ordinary", "CV5 — Ordinary Paired t-Test", [50, 100, 200, 500, 1000, 2000]),
        ("cv5", "nadeau_bengio", "CV5 — Nadeau-Bengio Corrected Test", [50, 100, 200, 500, 1000, 2000]),
        ("repcv5x10", "ordinary", "Repeated CV (5x10) — Ordinary Paired t-Test", [50, 100, 200, 500]),
        ("repcv5x10", "nadeau_bengio", "Repeated CV (5x10) — Nadeau-Bengio Corrected Test", [50, 100, 200, 500]),
    ]
    colors = ["#7f8c8d", "#3498db", "#2ecc71", "#f39c12", "#e74c3c"]

    for ax, (proto, ttype, title, n_vals) in zip(axes.flat, panels):
        sub = overall[(overall["protocol_id"] == proto) & (overall["test_type"] == ttype)]
        for (gap_label, _, _), col in zip(GAP_BINS, colors):
            row = sub[sub["gap_group"] == gap_label]
            if row.empty:
                continue
            ys = [float(row[f"n_{n}"].iloc[0]) for n in n_vals]
            ax.plot(n_vals, ys, marker="o", linewidth=2.0, label=gap_label, color=col)

        ax.axhline(0.80, color="black", linestyle="--", linewidth=1.2, alpha=0.8, label="80% Power")
        ax.set_xscale("log")
        ax.set_xticks(n_vals)
        ax.set_xticklabels([str(n) for n in n_vals])
        ax.set_ylim(-0.02, 1.05)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Sample Size (n)")
        ax.set_ylabel("Mean Empirical Power")
        ax.grid(True, linestyle=":", alpha=0.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=True, fontsize=9)
    fig.suptitle(
        "Step 4 Task 2: Real-Data Planning Calculator (Pooled Across 7 Datasets)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=220)
    plt.close(fig)
