from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


SemanticType = Literal[
    "identifier",
    "target",
    "numeric",
    "categorical",
    "datetime",
    "text",
    "boolean",
    "unknown",
]


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    semantic_type: SemanticType = "unknown"
    description: str = ""
    missing_count: int = 0
    missing_pct: float = 0.0
    unique_count: int = 0
    unique_pct: float = 0.0
    examples: list[str] = Field(default_factory=list)
    stats: dict[str, Any] = Field(default_factory=dict)


class DatasetProfile(BaseModel):
    dataset_id: str
    filename: str
    created_at: datetime
    rows: int
    columns: int
    memory_usage_mb: float
    duplicate_rows: int
    column_profiles: list[ColumnProfile]
    correlations: list[dict[str, Any]] = Field(default_factory=list)
    target_candidates: list[str] = Field(default_factory=list)


class QualityIssue(BaseModel):
    issue: str
    column: str | None = None
    severity: Literal["Low", "Medium", "High"] = "Low"
    evidence: str
    recommendation: str


class DatasetInsight(BaseModel):
    insight: str
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str
    columns: list[str] = Field(default_factory=list)


class Recommendation(BaseModel):
    title: str
    recommendation: str
    reason: str
    evidence: str


class PlanStep(BaseModel):
    order: int
    action: str
    reason: str
    columns: list[str] = Field(default_factory=list)


class KnowledgeDocument(BaseModel):
    id: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class DatasetKnowledgeBase(BaseModel):
    dataset_id: str
    profile: DatasetProfile
    quality_issues: list[QualityIssue]
    insights: list[DatasetInsight]
    recommendations: list[Recommendation]
    documents: list[KnowledgeDocument]


class AnswerEvidence(BaseModel):
    document_id: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float | None = None


class AnswerResult(BaseModel):
    answer: str
    evidence: list[AnswerEvidence]
