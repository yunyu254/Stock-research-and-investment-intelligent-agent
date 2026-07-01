from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from apps.api.app.routers.analysis import router as analysis_router
from apps.api.app.routers.documents import router as documents_router
from apps.api.app.routers.evidence import router as evidence_router
from apps.api.app.routers.features import router as features_router
from apps.api.app.lifespan import app_lifespan
from apps.api.app.routers.health import router as health_router
from apps.api.app.routers.knowledge_base import router as knowledge_base_router
from apps.api.app.routers.market import router as market_router
from apps.api.app.routers.predictions import router as predictions_router
from apps.api.app.routers.securities import router as securities_router
from apps.api.app.routers.tasks import router as tasks_router
from shared.config import settings


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        lifespan=app_lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health_router)
    app.include_router(analysis_router)
    app.include_router(market_router)
    app.include_router(documents_router)
    app.include_router(evidence_router)
    app.include_router(features_router)
    app.include_router(knowledge_base_router)
    app.include_router(predictions_router)
    app.include_router(securities_router)
    app.include_router(tasks_router)
    return app


app = create_app()
