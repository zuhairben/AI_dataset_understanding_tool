# AI Dataset Understanding Tool

Upload CSV, Excel, Parquet, or JSON files, profile them, convert the findings into a dataset knowledge base, index that knowledge with Haystack-compatible components, and ask questions that are answered with evidence.

## Features

- FastAPI upload and question-answering API
- Streamlit frontend for upload, profiling, chat, plans, and report export
- Pandas/pyarrow ingestion for CSV, XLSX, Parquet, and JSON
- Profiling for schema, missingness, duplicates, cardinality, statistics, correlations, and class imbalance
- Schema, quality, insight, planner, and recommendation agents
- Haystack-first retrieval architecture with a local fallback when Haystack is not installed
- Local LLM support through Hugging Face Transformers
- Markdown EDA report generation

## Project Structure

```text
data_intelligence_bot/
  app/
    api/
      main.py                 # FastAPI app and routes
      schemas.py              # API request/response models
    core/
      config.py               # Runtime settings
      ids.py                  # Dataset id helpers
    domain/
      models.py               # Shared Pydantic domain models
    services/
      agents.py               # Schema, quality, insight, planner, recommendation agents
      ingestion.py            # File loading
      knowledge_base.py       # Document creation
      llm.py                  # LLM client with deterministic fallback
      profiler.py             # Dataset profiling
      qa.py                   # Retrieval augmented answering
      report.py               # Markdown report generator
      store.py                # In-memory dataset registry
    pipelines/
      indexing.py             # Haystack indexing and fallback retrieval
  streamlit_app.py            # Frontend
  requirements.txt
  .env.example
```

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.api.main:app --reload
```

In a second terminal:

```powershell
streamlit run streamlit_app.py
```

## Local LLM

By default, the app is configured to use Qwen locally through Hugging Face Transformers. No API server or API key is required.

```powershell
$env:LLM_PROVIDER="local"
$env:LLM_MODEL="Qwen/Qwen3-4B-Instruct-2507"
$env:LLM_DEVICE="auto"
$env:LLM_MAX_NEW_TOKENS="512"
```

The first run may download model weights if they are not already cached locally. If local inference dependencies or weights are unavailable, the app still falls back to deterministic answers grounded in retrieved profiling documents.
