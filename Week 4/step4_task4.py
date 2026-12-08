"""
CSIT332 Step 4 (Week 4) — Component C (Official Group 2 / Team Identity: Group 5)
Task 4: Map the Published Papers (audit_merged.csv) onto the Real-Data Calculator.

Follows csit332_step4_instructions.docx Task 4 rules strictly:
- Include: gap_metric == 'AUC' and sample_size, winner_score, runner_up_score all numeric.
  All others are kept in mapping.csv with verdict='indeterminate' and explicit reason.
- Gap: observed_gap = winner_score - runner_up_score (negative gaps preserved!).
  For the non-negative Task 3 logistic model, gap_for_model = max(observed_gap, 0.0)
  with negative_observed_gap flagged transparently.
- Protocol mapping:
  holdout -> split80
  kfold -> cv5
  repeated_kfold -> repcv5x10
  nested_cv -> cv5
  external, bootstrap, loocv, other -> indeterminate
- Sample size clamping:
  Below 50 -> 50 (flagged)
  Above protocol max n (2000 for split80/cv5; 500 for repcv5x10) -> max_n (flagged)
- Reliability: fitted Task 3 ordering reliability at (mapped_protocol, gap_for_model, clamped_n).
- Verdicts: reliable if >= 0.80 else unreliable; also reports counts & 95% Wilson CIs at 0.70, 0.80, 0.90.
- For k-fold papers, also reports Nadeau-Bengio power from Task 2 calculator.
"""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from step4_task2 import assign_gap_bin
from step4_task3 import predict_ordering_reliability

PROTOCOL_MAP = {
    "holdout": "split80",
    "kfold": "cv5",
    "repeated_kfold": "repcv5x10",
    "nested_cv": "cv5",
}

INDETERMINATE_PROTOCOLS = {"external", "bootstrap", "loocv", "other"}


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Compute exact 95% Wilson score confidence interval for proportion k/n."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n)) / n)) / denom
    return (max(0.0, float(center - half)), min(1.0, float(center + half)))


def lookup_nb_power_for_kfold(
    calc_overall: pd.DataFrame,
    gap: float,
    clamped_n: int,
) -> float:
    """
    Read Nadeau-Bengio power for a k-fold paper from the Task 2 overall calculator
    at its gap group and sample size (interpolating logarithmically between grid n if needed).
    """
    gap_group = assign_gap_bin(max(gap, 0.0))
    sub = calc_overall[
        (calc_overall["protocol_id"] == "cv5")
        & (calc_overall["test_type"] == "nadeau_bengio")
        & (calc_overall["gap_group"] == gap_group)
    ]
    if sub.empty:
        return np.nan
    row = sub.iloc[0]
    grid_n = np.array([50, 100, 200, 500, 1000, 2000], dtype=float)
    grid_p = np.array([float(row[f"n_{int(gn)}"]) for gn in grid_n], dtype=float)
    return float(np.interp(np.log(clamped_n), np.log(grid_n), grid_p))


def map_published_papers(
    audit_df: pd.DataFrame,
    models_dict: Dict[str, Dict[str, float]],
    calc_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Map every paper in audit_merged.csv onto the Task 3 ordering reliability model
    and (for kfold papers) the Task 2 Nadeau-Bengio power calculator.
    Returns (mapping_df, headline_summary_df).
    """
    calc_overall = calc_df[calc_df["subset"] == "overall"]
    mapped_rows = []

    for _, r in audit_df.iterrows():
        pid = int(r["paper_id"])
        metric = str(r["gap_metric"]).strip()
        raw_proto = str(r["protocol"]).strip().lower()

        n_val = pd.to_numeric(r["sample_size"], errors="coerce")
        w_val = pd.to_numeric(r["winner_score"], errors="coerce")
        ru_val = pd.to_numeric(r["runner_up_score"], errors="coerce")

        flags: List[str] = []
        indet_reasons: List[str] = []

        # Step 1: Inclusion check
        if metric != "AUC":
            indet_reasons.append(f"non_auc_metric:{metric}")
        if pd.isna(n_val):
            indet_reasons.append("missing_sample_size_NR")
        if pd.isna(w_val):
            indet_reasons.append("missing_winner_score_NR")
        if pd.isna(ru_val):
            indet_reasons.append("missing_runner_up_score_NR")

        observed_gap = float(w_val - ru_val) if (pd.notna(w_val) and pd.notna(ru_val)) else np.nan

        # Step 3: Protocol mapping check
        mapped_proto = PROTOCOL_MAP.get(raw_proto)
        if mapped_proto is None:
            indet_reasons.append(f"indeterminate_protocol:{raw_proto}")
        elif raw_proto == "nested_cv":
            flags.append("protocol_proxy:nested_cv->cv5")

        if indet_reasons:
            mapped_rows.append({
                "paper_id": pid,
                "sample_size": float(n_val) if pd.notna(n_val) else np.nan,
                "clamped_n": np.nan,
                "protocol": raw_proto,
                "mapped_protocol": mapped_proto if mapped_proto else "",
                "gap_metric": metric,
                "observed_gap": observed_gap,
                "estimated_reliability": np.nan,
                "verdict": "indeterminate",
                "verdict_70": "indeterminate",
                "verdict_90": "indeterminate",
                "nb_power_kfold": np.nan,
                "indeterminate_reason": "; ".join(indet_reasons),
                "flags": "; ".join(flags) if flags else "indeterminate",
            })
            continue

        # Step 4: Sample-size clamping
        raw_n = float(n_val)
        max_n = 500.0 if mapped_proto == "repcv5x10" else 2000.0
        clamped_n = raw_n
        if raw_n < 50.0:
            clamped_n = 50.0
            flags.append("clamped_low_n(<50)")
        elif raw_n > max_n:
            clamped_n = max_n
            flags.append(f"clamped_high_n(>{int(max_n)})")

        # Step 2 & 5: Preserve negative observed_gap; use non-negative gap_for_model for Task 3 logit
        gap_for_model = observed_gap
        if observed_gap < 0.0:
            gap_for_model = 0.0
            flags.append("negative_observed_gap(model_gap_clamped_to_0)")

        est_rel = predict_ordering_reliability(models_dict, mapped_proto, gap_for_model, clamped_n)

        verdict_80 = "reliable" if est_rel >= 0.80 else "unreliable"
        verdict_70 = "reliable" if est_rel >= 0.70 else "unreliable"
        verdict_90 = "reliable" if est_rel >= 0.90 else "unreliable"

        nb_pwr = np.nan
        if raw_proto == "kfold":
            nb_pwr = lookup_nb_power_for_kfold(calc_overall, gap_for_model, int(round(clamped_n)))

        mapped_rows.append({
            "paper_id": pid,
            "sample_size": raw_n,
            "clamped_n": int(round(clamped_n)),
            "protocol": raw_proto,
            "mapped_protocol": mapped_proto,
            "gap_metric": metric,
            "observed_gap": observed_gap,
            "estimated_reliability": est_rel,
            "verdict": verdict_80,
            "verdict_70": verdict_70,
            "verdict_90": verdict_90,
            "nb_power_kfold": nb_pwr,
            "indeterminate_reason": "",
            "flags": "; ".join(flags) if flags else "none",
        })

    mapping_df = pd.DataFrame(mapped_rows)

    # Compute headline summary at thresholds 0.70, 0.80, 0.90
    mappable = mapping_df[mapping_df["verdict"] != "indeterminate"]
    n_mapped = len(mappable)
    n_indet = len(mapping_df) - n_mapped

    headline_rows = []
    for thresh, col in [(0.70, "verdict_70"), (0.80, "verdict"), (0.90, "verdict_90")]:
        n_unrel = int((mappable[col] == "unreliable").sum())
        n_rel = int((mappable[col] == "reliable").sum())
        pct_unrel = 100.0 * n_unrel / n_mapped if n_mapped > 0 else np.nan
        ci_lo, ci_hi = wilson_ci(n_unrel, n_mapped)
        headline_rows.append({
            "threshold": thresh,
            "total_papers": len(mapping_df),
            "indeterminate_count": n_indet,
            "mapped_count": n_mapped,
            "reliable_count": n_rel,
            "unreliable_count": n_unrel,
            "unreliable_pct": pct_unrel,
            "wilson_ci95_low_pct": 100.0 * ci_lo,
            "wilson_ci95_high_pct": 100.0 * ci_hi,
        })

    return mapping_df, pd.DataFrame(headline_rows)
