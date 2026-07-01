# Tech Stack Overview

## Positioning

This repository is not a toy chatbot wrapper. It is a research-oriented application stack that combines data ingestion, typed APIs, evidence extraction, feature engineering, lightweight forecasting and memory-aware synthesis.

## Core Stack

- Language:
  - Python for backend services and data pipelines
  - JavaScript for the repository overview UI
- Backend:
  - FastAPI
  - Pydantic
  - SQLAlchemy
- Data:
  - SQLite by default
  - optional PostgreSQL and Redis support through configuration
- Frontend:
  - React
  - Vite
  - Tailwind CSS

## Technical Signals

- API-first design:
  - analysis, market, document, evidence, feature, prediction and task capabilities are separated into routers
- Pipeline decomposition:
  - ingestion, extraction, features and forecast live in dedicated modules rather than a single script
- Structured outputs:
  - single-stock and market-overview analysis are emitted as explicit payloads suitable for downstream orchestration
- Config boundary:
  - environment settings are centralized and typed
- Memory-aware logic:
  - analysis memory and market memory support cross-run comparison instead of one-shot output
- Vendor abstraction:
  - optional external services exist behind config flags and adapter layers

## What A Reviewer Can Learn From This Snapshot

- how the system separates orchestration from business logic
- how market data, documents and evidences are normalized before synthesis
- how typed schemas and database models are used to keep interfaces stable
- how public-safe defaults can preserve inspectable architecture without exposing private infrastructure

## What Is Intentionally Missing

- private credentials
- runtime databases and artifacts
- deployment assets and remote infrastructure notes
- internal documents and collaborator-specific materials
