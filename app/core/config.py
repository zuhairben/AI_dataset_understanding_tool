from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field


class Settings(BaseModel):
    app_name: str = "AI Dataset Understanding Tool"
    upload_dir: Path = Path("data/uploads")
    max_upload_mb: int = 100
    llm_provider: str = "local"
    llm_model: str = "Qwen/Qwen3-4B-Instruct-2507"
    llm_device: str = "auto"
    llm_max_new_tokens: int = 512
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k: int = Field(default=5, ge=1, le=20)


@lru_cache
def get_settings() -> Settings:
    settings = Settings(
        app_name=os.getenv("APP_NAME", "AI Dataset Understanding Tool"),
        upload_dir=Path(os.getenv("UPLOAD_DIR", "data/uploads")),
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "100")),
        llm_provider=os.getenv("LLM_PROVIDER", "local"),
        llm_model=os.getenv("LLM_MODEL", "Qwen/Qwen3-4B-Instruct-2507"),
        llm_device=os.getenv("LLM_DEVICE", "auto"),
        llm_max_new_tokens=int(os.getenv("LLM_MAX_NEW_TOKENS", "512")),
        embedding_model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        top_k=int(os.getenv("TOP_K", "5")),
    )
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    return settings
