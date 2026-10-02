"""Aggregation utilities used for the manuscript's normalized SHAP analysis."""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


def aggregate_periods(
    shap_values: np.ndarray,
    feature_names: Sequence[str],
    encoder_steps: int,
    exclude_features: Iterable[str] = ("season",),
) -> Mapping[str, pd.DataFrame]:
    """Aggregate mean absolute SHAP for full, encoder, and decoder periods."""

    values = np.asarray(shap_values)
    if values.ndim != 3:
        raise ValueError("shap_values must have shape (samples, time, features).")
    if values.shape[2] != len(feature_names):
        raise ValueError("feature_names length does not match the feature dimension.")
    if not 0 < encoder_steps <= values.shape[1]:
        raise ValueError("encoder_steps must be within the SHAP time dimension.")

    excluded = set(exclude_features)
    periods = {
        "full": slice(None),
        "encoder": slice(0, encoder_steps),
        "decoder": slice(encoder_steps, None),
    }
    output: dict[str, pd.DataFrame] = {}
    for period, time_slice in periods.items():
        mean_abs = np.abs(values[:, time_slice, :]).mean(axis=(0, 1))
        frame = pd.DataFrame({"variable": feature_names, "mean_abs_shap": mean_abs})
        frame = frame.loc[~frame["variable"].isin(excluded)].copy()
        frame = frame.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        output[period] = frame
    return output


def normalize_within_groups(
    frame: pd.DataFrame,
    group_columns: Sequence[str] = ("site", "stage"),
) -> pd.DataFrame:
    """Normalize mean absolute SHAP values and rank variables within each group."""

    required = set(group_columns) | {"variable", "mean_abs_shap"}
    missing = required.difference(frame.columns)
    if missing:
        raise KeyError(f"Missing columns: {sorted(missing)}")
    result = frame.copy()
    result["group_shap_sum"] = result.groupby(list(group_columns))["mean_abs_shap"].transform("sum")
    result["shap_ratio"] = result["mean_abs_shap"] / result["group_shap_sum"]
    result["rank"] = result.groupby(list(group_columns))["shap_ratio"].rank(
        method="min", ascending=False
    )
    return result


def compare_stage_importance(
    stage0: pd.DataFrame,
    stage12: pd.DataFrame,
    top_n: int = 6,
    change_quantile: float = 0.75,
) -> pd.DataFrame:
    """Compare normalized Stage 0 and Stage 1-2 importance values."""

    columns = ["site", "variable", "shap_ratio", "rank"]
    base = stage0[columns].rename(
        columns={"shap_ratio": "base_ratio", "rank": "base_rank"}
    )
    target = stage12[columns].rename(
        columns={"shap_ratio": "target_ratio", "rank": "target_rank"}
    )
    result = base.merge(target, on=["site", "variable"], how="outer")
    result[["base_ratio", "target_ratio"]] = result[
        ["base_ratio", "target_ratio"]
    ].fillna(0.0)
    result["delta"] = result["target_ratio"] - result["base_ratio"]
    result["abs_delta"] = result["delta"].abs()
    nonzero = result.loc[result["abs_delta"] > 0, "abs_delta"]
    threshold = float(nonzero.quantile(change_quantile)) if len(nonzero) else 0.0
    result["change_threshold"] = threshold
    result["base_present"] = result["base_rank"].le(top_n)
    result["target_present"] = result["target_rank"].le(top_n)

    def classify(row: pd.Series) -> str:
        if not row.base_present and row.target_present:
            return "new"
        if row.base_present and not row.target_present:
            return "gone"
        if row.base_present and row.target_present:
            if row.abs_delta > threshold:
                return "increase" if row.delta > 0 else "decrease"
            return "stable"
        return "not_displayed"

    result["status"] = result.apply(classify, axis=1)
    return result.sort_values(["site", "variable"]).reset_index(drop=True)


__all__ = ["aggregate_periods", "compare_stage_importance", "normalize_within_groups"]
