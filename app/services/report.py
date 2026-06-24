from __future__ import annotations

from app.domain.models import DatasetKnowledgeBase, PlanStep


def generate_markdown_report(kb: DatasetKnowledgeBase, plan: list[PlanStep]) -> str:
    profile = kb.profile
    lines = [
        f"# Dataset Report: {profile.filename}",
        "",
        "## Dataset Summary",
        f"- Rows: {profile.rows}",
        f"- Columns: {profile.columns}",
        f"- Memory Usage MB: {profile.memory_usage_mb}",
        f"- Duplicate Rows: {profile.duplicate_rows}",
        f"- Target Candidates: {', '.join(profile.target_candidates) or 'None detected'}",
        "",
        "## Schema Analysis",
    ]

    for column in profile.column_profiles:
        lines.extend(
            [
                f"### {column.name}",
                f"- Type: {column.dtype}",
                f"- Semantic Type: {column.semantic_type}",
                f"- Missing: {column.missing_pct}%",
                f"- Unique: {column.unique_count} ({column.unique_pct}%)",
                f"- Description: {column.description}",
                "",
            ]
        )

    lines.extend(["## Quality Report"])
    if kb.quality_issues:
        for issue in kb.quality_issues:
            lines.extend(
                [
                    f"- **{issue.severity} - {issue.issue}**",
                    f"  Column: {issue.column or 'dataset'}",
                    f"  Evidence: {issue.evidence}",
                    f"  Recommendation: {issue.recommendation}",
                ]
            )
    else:
        lines.append("- No major quality issues detected.")

    lines.extend(["", "## Insights"])
    if kb.insights:
        for insight in kb.insights:
            lines.append(f"- {insight.insight} Confidence: {insight.confidence}. Evidence: {insight.evidence}")
    else:
        lines.append("- No advanced insights detected yet.")

    lines.extend(["", "## Recommendations"])
    for recommendation in kb.recommendations:
        lines.append(f"- **{recommendation.title}:** {recommendation.recommendation} Reason: {recommendation.reason}")

    lines.extend(["", "## ML Preparation Plan"])
    for step in plan:
        columns = f" Columns: {', '.join(step.columns)}." if step.columns else ""
        lines.append(f"{step.order}. {step.action}. Reason: {step.reason}.{columns}")

    return "\n".join(lines) + "\n"
