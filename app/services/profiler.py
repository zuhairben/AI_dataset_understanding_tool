from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from app.domain.models import ColumnProfile, DatasetProfile


def _examples(series: pd.Series, limit: int = 5) -> list[str]:
    values = series.dropna().astype(str).unique().tolist()
    return values[:limit]


def _numeric_stats(series: pd.Series) -> dict[str, Any]:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.dropna().empty:
        return {}
    quantiles = numeric.quantile([0.25, 0.5, 0.75]).to_dict()
    return {
        "mean": round(float(numeric.mean()), 4),
        "median": round(float(numeric.median()), 4),
        "std": round(float(numeric.std()), 4) if len(numeric.dropna()) > 1 else 0.0,
        "min": round(float(numeric.min()), 4),
        "max": round(float(numeric.max()), 4),
        "p25": round(float(quantiles.get(0.25, 0.0)), 4),
        "p75": round(float(quantiles.get(0.75, 0.0)), 4),
    }


def _categorical_stats(series: pd.Series) -> dict[str, Any]:
    counts = series.dropna().astype(str).value_counts().head(10)
    return {"top_values": counts.to_dict()}


def _column_stats(series: pd.Series) -> dict[str, Any]:
    if pd.api.types.is_numeric_dtype(series):
        return _numeric_stats(series)
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_object_dtype(series) or pd.api.types.is_categorical_dtype(series):
        return _categorical_stats(series)
    if pd.api.types.is_datetime64_any_dtype(series):
        cleaned = series.dropna()
        if cleaned.empty:
            return {}
        return {"min": str(cleaned.min()), "max": str(cleaned.max())}
    return {}


def _correlations(df: pd.DataFrame, threshold: float = 0.75) -> list[dict[str, Any]]:
    numeric = df.select_dtypes(include="number")
    if numeric.shape[1] < 2:
        return []

    corr = numeric.corr(numeric_only=True).abs()
    results: list[dict[str, Any]] = []
    for i, left in enumerate(corr.columns):
        for right in corr.columns[i + 1 :]:
            value = corr.loc[left, right]
            if pd.notna(value) and value >= threshold:
                results.append({"left": left, "right": right, "correlation": round(float(value), 4)})
    return sorted(results, key=lambda item: item["correlation"], reverse=True)


def profile_dataframe(df: pd.DataFrame, dataset_id: str, filename: str) -> DatasetProfile:
    rows, columns = df.shape
    column_profiles: list[ColumnProfile] = []

    for name in df.columns:
        series = df[name]
        missing_count = int(series.isna().sum())
        unique_count = int(series.nunique(dropna=True))
        column_profiles.append(
            ColumnProfile(
                name=str(name),
                dtype=str(series.dtype),
                missing_count=missing_count,
                missing_pct=round((missing_count / rows * 100) if rows else 0.0, 2),
                unique_count=unique_count,
                unique_pct=round((unique_count / rows * 100) if rows else 0.0, 2),
                examples=_examples(series),
                stats=_column_stats(series),
            )
        )

    target_candidates = [
        profile.name
        for profile in column_profiles
        if profile.name.lower() in {"target", "label", "class", "churn", "outcome", "y"}
        or (profile.unique_count == 2 and profile.unique_pct < 20)
    ]

    return DatasetProfile(
        dataset_id=dataset_id,
        filename=filename,
        created_at=datetime.utcnow(),
        rows=rows,
        columns=columns,
        memory_usage_mb=round(float(df.memory_usage(deep=True).sum()) / 1024 / 1024, 3),
        duplicate_rows=int(df.duplicated().sum()),
        column_profiles=column_profiles,
        correlations=_correlations(df),
        target_candidates=target_candidates[:5],
    )
