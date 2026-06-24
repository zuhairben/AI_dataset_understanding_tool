from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.api.schemas import AskRequest, AskResponse, PlanResponse, ReportResponse, UploadResponse
from app.core.config import get_settings
from app.core.ids import new_dataset_id
from app.pipelines.indexing import INDEX
from app.services.agents import DataQualityAgent, InsightAgent, PlannerAgent, RecommendationAgent, SchemaAgent
from app.services.ingestion import UnsupportedDatasetError, load_dataframe, normalize_dataframe
from app.services.knowledge_base import create_knowledge_base
from app.services.qa import answer_question
from app.services.report import generate_markdown_report
from app.services.store import REGISTRY
from app.services.profiler import profile_dataframe


settings = get_settings()
app = FastAPI(title=settings.app_name)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "index_backend": INDEX.backend_name}


@app.post("/datasets", response_model=UploadResponse)
async def upload_dataset(file: UploadFile = File(...)) -> UploadResponse:
    content = await file.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File exceeds {settings.max_upload_mb} MB limit.")

    try:
        df = normalize_dataframe(load_dataframe(file.filename or "dataset", content))
    except UnsupportedDatasetError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse dataset: {exc}") from exc

    dataset_id = new_dataset_id(file.filename or "dataset", content)
    profile = profile_dataframe(df, dataset_id=dataset_id, filename=file.filename or "dataset")
    profile = SchemaAgent().enrich(profile)
    quality_issues = DataQualityAgent().analyze(df, profile)
    insights = InsightAgent().generate(df, profile, quality_issues)
    recommendations = RecommendationAgent().recommend(profile)
    knowledge_base = create_knowledge_base(profile, quality_issues, insights, recommendations)

    REGISTRY.put(knowledge_base)
    INDEX.index(knowledge_base.documents)

    return UploadResponse(
        dataset_id=dataset_id,
        filename=file.filename or "dataset",
        backend=INDEX.backend_name,
        profile=profile,
        quality_issues=quality_issues,
        insights=insights,
        recommendations=recommendations,
    )


@app.get("/datasets")
def list_datasets() -> list[dict[str, str | int]]:
    return [
        {
            "dataset_id": kb.dataset_id,
            "filename": kb.profile.filename,
            "rows": kb.profile.rows,
            "columns": kb.profile.columns,
        }
        for kb in REGISTRY.list()
    ]


@app.get("/datasets/{dataset_id}")
def get_dataset(dataset_id: str):
    kb = REGISTRY.get(dataset_id)
    if not kb:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return kb


@app.post("/datasets/{dataset_id}/ask", response_model=AskResponse)
async def ask_dataset(dataset_id: str, payload: AskRequest) -> AskResponse:
    if not REGISTRY.get(dataset_id):
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return await answer_question(dataset_id=dataset_id, question=payload.question, settings=settings)


@app.get("/datasets/{dataset_id}/plan", response_model=PlanResponse)
def prepare_plan(dataset_id: str) -> PlanResponse:
    kb = REGISTRY.get(dataset_id)
    if not kb:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    steps = PlannerAgent().plan(kb.profile, kb.quality_issues)
    return PlanResponse(dataset_id=dataset_id, steps=steps)


@app.get("/datasets/{dataset_id}/report", response_model=ReportResponse)
def report(dataset_id: str) -> ReportResponse:
    kb = REGISTRY.get(dataset_id)
    if not kb:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    plan = PlannerAgent().plan(kb.profile, kb.quality_issues)
    return ReportResponse(dataset_id=dataset_id, markdown=generate_markdown_report(kb, plan))
