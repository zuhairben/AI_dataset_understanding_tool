from __future__ import annotations

from app.domain.models import (
    DatasetInsight,
    DatasetKnowledgeBase,
    DatasetProfile,
    KnowledgeDocument,
    QualityIssue,
    Recommendation,
)


def _doc_id(dataset_id: str, kind: str, key: str) -> str:
    safe_key = "".join(ch.lower() if ch.isalnum() else "-" for ch in key).strip("-")
    return f"{dataset_id}:{kind}:{safe_key}"


def create_documents(
    profile: DatasetProfile,
    quality_issues: list[QualityIssue],
    insights: list[DatasetInsight],
    recommendations: list[Recommendation],
) -> list[KnowledgeDocument]:
    documents: list[KnowledgeDocument] = [
        KnowledgeDocument(
            id=_doc_id(profile.dataset_id, "summary", "dataset"),
            content=(
                f"Dataset Summary\n"
                f"File: {profile.filename}\n"
                f"Rows: {profile.rows}\n"
                f"Columns: {profile.columns}\n"
                f"Memory usage MB: {profile.memory_usage_mb}\n"
                f"Duplicate rows: {profile.duplicate_rows}\n"
                f"Target candidates: {', '.join(profile.target_candidates) or 'None detected'}"
            ),
            metadata={"kind": "summary", "dataset_id": profile.dataset_id},
        )
    ]

    for column in profile.column_profiles:
        stats = "\n".join(f"{key}: {value}" for key, value in column.stats.items()) or "No statistics available."
        documents.append(
            KnowledgeDocument(
                id=_doc_id(profile.dataset_id, "schema", column.name),
                content=(
                    f"Column: {column.name}\n"
                    f"Data type: {column.dtype}\n"
                    f"Semantic type: {column.semantic_type}\n"
                    f"Description: {column.description}\n"
                    f"Missing values: {column.missing_count} ({column.missing_pct}%)\n"
                    f"Unique values: {column.unique_count} ({column.unique_pct}%)\n"
                    f"Examples: {', '.join(column.examples) or 'None'}\n"
                    f"Statistics:\n{stats}"
                ),
                metadata={
                    "kind": "schema",
                    "dataset_id": profile.dataset_id,
                    "column": column.name,
                    "semantic_type": column.semantic_type,
                },
            )
        )

    for issue in quality_issues:
        key = f"{issue.issue}-{issue.column or 'dataset'}"
        documents.append(
            KnowledgeDocument(
                id=_doc_id(profile.dataset_id, "quality", key),
                content=(
                    f"Data Quality Issue: {issue.issue}\n"
                    f"Column: {issue.column or 'dataset'}\n"
                    f"Severity: {issue.severity}\n"
                    f"Evidence: {issue.evidence}\n"
                    f"Recommendation: {issue.recommendation}"
                ),
                metadata={
                    "kind": "quality",
                    "dataset_id": profile.dataset_id,
                    "column": issue.column,
                    "severity": issue.severity,
                },
            )
        )

    for idx, insight in enumerate(insights, start=1):
        documents.append(
            KnowledgeDocument(
                id=_doc_id(profile.dataset_id, "insight", str(idx)),
                content=(
                    f"Insight: {insight.insight}\n"
                    f"Confidence: {insight.confidence}\n"
                    f"Evidence: {insight.evidence}\n"
                    f"Columns: {', '.join(insight.columns) or 'dataset'}"
                ),
                metadata={"kind": "insight", "dataset_id": profile.dataset_id, "columns": insight.columns},
            )
        )

    for corr in profile.correlations:
        key = f"{corr['left']}-{corr['right']}"
        documents.append(
            KnowledgeDocument(
                id=_doc_id(profile.dataset_id, "correlation", key),
                content=(
                    f"Correlation: {corr['left']} and {corr['right']}\n"
                    f"Absolute correlation: {corr['correlation']}\n"
                    f"Evidence: These columns may contain overlapping predictive information."
                ),
                metadata={"kind": "correlation", "dataset_id": profile.dataset_id, "columns": [corr["left"], corr["right"]]},
            )
        )

    for recommendation in recommendations:
        documents.append(
            KnowledgeDocument(
                id=_doc_id(profile.dataset_id, "recommendation", recommendation.title),
                content=(
                    f"Recommendation: {recommendation.title}\n"
                    f"Suggested action: {recommendation.recommendation}\n"
                    f"Reason: {recommendation.reason}\n"
                    f"Evidence: {recommendation.evidence}"
                ),
                metadata={"kind": "recommendation", "dataset_id": profile.dataset_id},
            )
        )

    return documents


def create_knowledge_base(
    profile: DatasetProfile,
    quality_issues: list[QualityIssue],
    insights: list[DatasetInsight],
    recommendations: list[Recommendation],
) -> DatasetKnowledgeBase:
    return DatasetKnowledgeBase(
        dataset_id=profile.dataset_id,
        profile=profile,
        quality_issues=quality_issues,
        insights=insights,
        recommendations=recommendations,
        documents=create_documents(profile, quality_issues, insights, recommendations),
    )
