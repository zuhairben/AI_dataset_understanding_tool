from __future__ import annotations

from pydantic import BaseModel

from app.domain.models import AnswerResult, DatasetInsight, DatasetProfile, PlanStep, QualityIssue, Recommendation


class UploadResponse(BaseModel):
    dataset_id: str
    filename: str
    backend: str
    profile: DatasetProfile
    quality_issues: list[QualityIssue]
    insights: list[DatasetInsight]
    recommendations: list[Recommendation]


class AskRequest(BaseModel):
    question: str


class AskResponse(AnswerResult):
    pass


class PlanResponse(BaseModel):
    dataset_id: str
    steps: list[PlanStep]


class ReportResponse(BaseModel):
    dataset_id: str
    markdown: str
