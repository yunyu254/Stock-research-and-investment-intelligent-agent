# Stock Research Agent

Public engineering snapshot of a local-first stock research system. This repository is intentionally centered on architecture, typed interfaces, data pipelines and analysis orchestration. Private runtime assets, deployment bridges, credentials and organization-specific material are excluded.

## Overview

The system is built to turn heterogeneous market inputs into structured research outputs rather than free-form chat only. Its core path is:

1. ingest market and news data
2. normalize documents and extract evidence
3. build features and prediction records
4. synthesize single-stock and market-level analysis packs
5. expose the results through stable HTTP interfaces

The public snapshot keeps the code that expresses this pipeline and removes anything tied to private infrastructure or live operations.

## Engineering Highlights

- Structured analysis output:
  - single-stock decision packs
  - market-overview packs
  - tool-readiness and observability payloads
- Multi-stage research loop:
  - ingestion
  - extraction
  - feature construction
  - prediction generation
  - memory-aware report synthesis
- Strong typing:
  - Pydantic schemas for API contracts
  - SQLAlchemy models for persistent entities
  - explicit settings model for configuration boundaries
- Extensible integrations:
  - optional LLM-backed extraction
  - optional vendor news adapters
  - optional local or remote knowledge search backends

## Repository Structure

```text
apps/api/app/          FastAPI app, routers, response schemas and analysis services
services/              Ingestion, extraction, feature building and forecast modules
shared/config/         Public-safe settings model and environment parsing
shared/db/             SQLAlchemy base, session management and table models
shared/stock_pool/     Small illustrative pool and research profile examples
frontend-react/        Static repository overview page
docs/                  Public release boundary and upload review documents
```

## System Layout

### API Layer

- `apps/api/app/main.py`
  wires the FastAPI application and registers routers for analysis, market, documents, evidence, features, predictions and task pipelines.

### Analysis Layer

- `analysis_service.py` builds the final research payloads by combining:
  - security metadata
  - documents
  - evidences
  - feature snapshots
  - predictions
  - historical memory records

### Task Layer

- `task_service.py` orchestrates asynchronous or background-friendly workflows such as:
  - market ingestion
  - news refresh
  - evidence extraction
  - feature building
  - prediction building

### Data Layer

- `shared/db/models/` defines tables for securities, raw documents, evidence items, features, predictions and task logs.
- `shared/config/settings.py` centralizes runtime configuration and public-safe defaults.

## Representative Interfaces

- `GET /api/analysis/tool-readiness`
- `GET /api/analysis/stock/{security_code}`
- `GET /api/analysis/decision/{security_code}`
- `GET /api/analysis/market-overview`
- `POST /api/tasks/refresh-news-pipeline`
- `POST /api/tasks/build-features`
- `POST /api/tasks/build-predictions`

## Local Run

1. Create a Python environment from `requirements.txt`.
2. Copy `.env.example` to `.env`.
3. Keep secret fields and external service URLs empty unless you own the corresponding local setup.
4. Start the API:

```bash
uvicorn apps.api.app.main:app --reload --host 127.0.0.1 --port 8000
```

5. Optional UI preview:

```bash
cd frontend-react
npm install
npm run dev
```

## Public Snapshot Limits

- No real API keys, vendor accounts, model gateway secrets or private workflow credentials
- No runtime databases, exported datasets, caches, artifacts, logs or debug traces
- No deployment scripts, remote bridges, SSH assets or infrastructure notes
- No organization identifiers, internal handoff material or collaborator-specific context
- No proprietary SDK binaries or private source documents

## Notes

- `shared/stock_pool/` contains a small illustrative sample, not a production universe.
- Optional integrations remain as interfaces or empty placeholders so the architecture stays inspectable without exposing private environments.
- `frontend-react/` is a static overview page for repository visitors, not an operations console.
- A compact reviewer-oriented summary is available in `docs/TECH_STACK_OVERVIEW.md`.
- Suggested GitHub repository metadata and upload steps are available in `docs/GITHUB_REPOSITORY_METADATA.md` and `docs/GITHUB_UPLOAD_GUIDE.md`.
