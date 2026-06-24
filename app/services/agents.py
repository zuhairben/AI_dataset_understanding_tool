from __future__ import annotations

import re

import pandas as pd

from app.domain.models import (
    ColumnProfile,
    DatasetInsight,
    DatasetProfile,
    PlanStep,
    QualityIssue,
    Recommendation,
    SemanticType,
)


IDENTIFIER_PATTERNS = ("id", "uuid", "guid", "key", "number", "code")
TARGET_PATTERNS = ("target", "label", "class", "churn", "outcome", "default", "converted", "y")


class SchemaAgent:
    def enrich(self, profile: DatasetProfile) -> DatasetProfile:
        enriched = []
        target_names = set(profile.target_candidates[:1])
        for column in profile.column_profiles:
            semantic_type = self._semantic_type(column, target_names)
            enriched.append(
                column.model_copy(
                    update={
                        "semantic_type": semantic_type,
                        "description": self._description(column, semantic_type),
                    }
                )
            )
        return profile.model_copy(update={"column_profiles": enriched})

    def _semantic_type(self, column: ColumnProfile, target_names: set[str]) -> SemanticType:
        name = column.name.lower()
        dtype = column.dtype.lower()

        if column.name in target_names or name in TARGET_PATTERNS:
            return "target"
        if column.unique_pct >= 95 and any(pattern in name for pattern in IDENTIFIER_PATTERNS):
            return "identifier"
        if "date" in name or "time" in name or "datetime" in dtype:
            return "datetime"
        if "bool" in dtype or column.unique_count == 2:
            return "boolean"
        if any(token in dtype for token in ("int", "float", "double", "decimal")):
            return "numeric"
        if column.unique_count <= 50:
            return "categorical"
        if column.stats.get("top_values"):
            return "text"
        return "unknown"

    def _description(self, column: ColumnProfile, semantic_type: SemanticType) -> str:
        readable = re.sub(r"[_\-]+", " ", column.name).strip()
        if semantic_type == "identifier":
            return f"Unique identifier field for {readable}."
        if semantic_type == "target":
            return f"Likely prediction target or label represented by {readable}."
        if semantic_type == "numeric":
            return f"Numeric feature measuring {readable}."
        if semantic_type == "categorical":
            return f"Categorical feature describing {readable}."
        if semantic_type == "datetime":
            return f"Date or time feature for {readable}."
        if semantic_type == "boolean":
            return f"Binary flag for {readable}."
        if semantic_type == "text":
            return f"Free-text or high-cardinality descriptive field for {readable}."
        return f"Column representing {readable}."


class DataQualityAgent:
    def analyze(self, df: pd.DataFrame, profile: DatasetProfile) -> list[QualityIssue]:
        issues: list[QualityIssue] = []

        if profile.duplicate_rows:
            pct = round(profile.duplicate_rows / profile.rows * 100, 2) if profile.rows else 0.0
            issues.append(
                QualityIssue(
                    issue="Duplicate Rows",
                    severity="High" if pct >= 10 else "Medium",
                    evidence=f"{profile.duplicate_rows} duplicate rows ({pct}%).",
                    recommendation="Drop exact duplicates before model training unless duplicates are meaningful events.",
                )
            )

        for column in profile.column_profiles:
            if column.missing_pct >= 40:
                severity = "High"
            elif column.missing_pct >= 15:
                severity = "Medium"
            elif column.missing_pct > 0:
                severity = "Low"
            else:
                severity = ""

            if severity:
                issues.append(
                    QualityIssue(
                        issue="High Missingness" if severity in {"High", "Medium"} else "Missing Values",
                        column=column.name,
                        severity=severity,
                        evidence=f"{column.name} has {column.missing_pct}% missing values.",
                        recommendation=self._missing_recommendation(column),
                    )
                )

            if column.semantic_type == "identifier":
                issues.append(
                    QualityIssue(
                        issue="Identifier Column",
                        column=column.name,
                        severity="Medium",
                        evidence=f"{column.name} has {column.unique_pct}% unique values and appears to be an identifier.",
                        recommendation="Exclude identifier columns from predictive features.",
                    )
                )

            if column.semantic_type == "target" and column.missing_pct > 0:
                issues.append(
                    QualityIssue(
                        issue="Target Missing Values",
                        column=column.name,
                        severity="High",
                        evidence=f"Target candidate {column.name} has {column.missing_pct}% missing values.",
                        recommendation="Remove rows with missing target values or obtain labels before supervised training.",
                    )
                )

        for column in profile.column_profiles:
            if column.semantic_type != "numeric" or not column.stats:
                continue
            q1 = column.stats.get("p25")
            q3 = column.stats.get("p75")
            min_value = column.stats.get("min")
            max_value = column.stats.get("max")
            if q1 is None or q3 is None or min_value is None or max_value is None:
                continue
            iqr = q3 - q1
            if iqr > 0 and (min_value < q1 - 3 * iqr or max_value > q3 + 3 * iqr):
                issues.append(
                    QualityIssue(
                        issue="Potential Outliers",
                        column=column.name,
                        severity="Medium",
                        evidence=f"{column.name} ranges from {min_value} to {max_value}, beyond a 3 IQR boundary.",
                        recommendation="Review outliers and consider capping, transformation, or robust models.",
                    )
                )

        return issues

    def _missing_recommendation(self, column: ColumnProfile) -> str:
        if column.semantic_type == "numeric":
            return "Consider median imputation and add a missingness indicator if the missing rate is meaningful."
        if column.semantic_type in {"categorical", "boolean"}:
            return "Consider imputing an 'Unknown' category or using the most frequent value."
        return "Investigate why values are missing before imputation or removal."


class InsightAgent:
    def generate(self, df: pd.DataFrame, profile: DatasetProfile, issues: list[QualityIssue]) -> list[DatasetInsight]:
        insights: list[DatasetInsight] = []

        if profile.target_candidates:
            target = profile.target_candidates[0]
            target_series = df[target].dropna() if target in df else pd.Series(dtype=object)
            if not target_series.empty:
                distribution = target_series.astype(str).value_counts(normalize=True).to_dict()
                majority = max(distribution.values()) if distribution else 0.0
                insights.append(
                    DatasetInsight(
                        insight=f"{target} appears to be the primary target variable.",
                        confidence=0.86,
                        evidence=f"Detected target candidate with class distribution: {distribution}.",
                        columns=[target],
                    )
                )
                if majority >= 0.75:
                    insights.append(
                        DatasetInsight(
                            insight=f"{target} is imbalanced.",
                            confidence=0.82,
                            evidence=f"The majority class represents {round(majority * 100, 2)}% of labeled rows.",
                            columns=[target],
                        )
                    )

        for corr in profile.correlations[:10]:
            insights.append(
                DatasetInsight(
                    insight=f"{corr['left']} and {corr['right']} are highly correlated.",
                    confidence=min(0.95, float(corr["correlation"])),
                    evidence=f"Absolute correlation is {corr['correlation']}.",
                    columns=[corr["left"], corr["right"]],
                )
            )

        high_missing = [issue for issue in issues if issue.issue == "High Missingness" and issue.severity == "High"]
        if high_missing:
            columns = [issue.column for issue in high_missing if issue.column]
            insights.append(
                DatasetInsight(
                    insight="Some features may be weak candidates because of severe missingness.",
                    confidence=0.88,
                    evidence=", ".join(issue.evidence for issue in high_missing[:5]),
                    columns=columns,
                )
            )

        return insights


class PlannerAgent:
    def plan(self, profile: DatasetProfile, issues: list[QualityIssue]) -> list[PlanStep]:
        steps: list[PlanStep] = []
        order = 1

        if profile.duplicate_rows:
            steps.append(PlanStep(order=order, action="drop duplicates", reason="Duplicate rows can bias profiling and training."))
            order += 1

        missing_columns = [issue.column for issue in issues if issue.column and "Missing" in issue.issue]
        if missing_columns:
            steps.append(
                PlanStep(
                    order=order,
                    action="impute missing values",
                    reason="Missing values are present in modeling features.",
                    columns=sorted(set(missing_columns)),
                )
            )
            order += 1

        identifier_columns = [column.name for column in profile.column_profiles if column.semantic_type == "identifier"]
        if identifier_columns:
            steps.append(
                PlanStep(
                    order=order,
                    action="drop identifier columns",
                    reason="Identifiers are usually not generalizable predictive features.",
                    columns=identifier_columns,
                )
            )
            order += 1

        categorical_columns = [column.name for column in profile.column_profiles if column.semantic_type in {"categorical", "boolean"}]
        if categorical_columns:
            steps.append(
                PlanStep(
                    order=order,
                    action="encode categorical columns",
                    reason="Most ML algorithms require numeric feature matrices.",
                    columns=categorical_columns,
                )
            )
            order += 1

        numeric_columns = [column.name for column in profile.column_profiles if column.semantic_type == "numeric"]
        if numeric_columns:
            steps.append(
                PlanStep(
                    order=order,
                    action="scale numeric columns when model-sensitive",
                    reason="Linear models, neural networks, and distance-based models benefit from scaled numeric features.",
                    columns=numeric_columns,
                )
            )

        return steps


class RecommendationAgent:
    def recommend(self, profile: DatasetProfile) -> list[Recommendation]:
        target = profile.target_candidates[0] if profile.target_candidates else None
        has_mixed_features = any(column.semantic_type == "categorical" for column in profile.column_profiles) and any(
            column.semantic_type == "numeric" for column in profile.column_profiles
        )

        if target:
            target_profile = next((column for column in profile.column_profiles if column.name == target), None)
            if target_profile and target_profile.unique_count <= 20:
                return [
                    Recommendation(
                        title="Recommended Model",
                        recommendation="Start with gradient boosted trees such as XGBoost, LightGBM, or CatBoost.",
                        reason="The dataset appears to be tabular classification with mixed feature types.",
                        evidence=f"Target candidate {target} has {target_profile.unique_count} distinct values across {profile.rows} rows.",
                    )
                ]
            return [
                Recommendation(
                    title="Recommended Model",
                    recommendation="Start with gradient boosted trees or random forests for tabular regression.",
                    reason="The target appears numeric or high-cardinality.",
                    evidence=f"Target candidate: {target}.",
                )
            ]

        if has_mixed_features:
            return [
                Recommendation(
                    title="Recommended Analysis",
                    recommendation="Identify a target variable before choosing a supervised ML model.",
                    reason="The dataset has mixed feature types, but no confident target was detected.",
                    evidence=f"Detected {profile.columns} columns and {profile.rows} rows.",
                )
            ]

        return [
            Recommendation(
                title="Recommended Analysis",
                recommendation="Use exploratory analysis first, then define a prediction target.",
                reason="No target variable was confidently detected.",
                evidence=f"Detected {profile.rows} rows and {profile.columns} columns.",
            )
        ]
